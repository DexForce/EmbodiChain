# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
"""Optimizer contracts, snapshot writeback rejection, and SceneBundle R1 guardrails."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from gs_world.ply_io import write_gaussian_ply
from gs_world.scene import (
    CollisionGeometryRef,
    GaussianLayerRef,
    SceneBundle,
    SceneCalibration,
    SceneObjectProposal,
    SceneProvenance,
    compute_file_sha256,
)
from embodichain.compute.geometry.lie import se3_exp
from embodichain.lab.gs_world import (
    PinholeViews,
    StateFrame,
    VisualPoseApplier,
    apply_visual_poses,
    fit_object_pose,
    load_scene_bundle,
)
from embodichain.lab.gs_world.gaussian import GaussianRenderer
from embodichain.lab.gs_world.gaussian_types import (
    GaussianImages,
    GaussianRenderLayout,
    GaussianRenderState,
    GaussianTarget,
    GaussianViews,
    GaussianVisual,
)
from embodichain.lab.gs_world.pose_fit import PoseEstimate
import embodichain.lab.gs_world.scene_ingest as scene_ingest


class PoseOracle:
    def render(self, frame, cameras, channels):
        matrix = frame.value.object_to_world
        rgb = matrix[:, :3, :].transpose(1, 2)[:, None]
        return frame.with_value(
            GaussianImages(
                {"rgb": rgb, "alpha": rgb.new_ones((2, 1, 4, 1))},
                cameras.cameras.view_ids,
                cameras.env_ids,
            )
        )


def test_fit_preserves_inputs_fixed_rows_and_final_diagnostics():
    initial = torch.eye(4, dtype=torch.float64).repeat(2, 1, 1)
    initial.requires_grad_()
    truth = initial.detach().clone()
    truth[0] = se3_exp(initial.new_tensor([0.04, -0.02, 0.03, 0.05, -0.03, 0.02]))
    views = GaussianViews(
        PinholeViews(
            torch.eye(3).repeat(2, 1, 1),
            torch.eye(4).repeat(2, 1, 1),
            4,
            1,
            view_ids=("a", "b"),
        ),
        (0, 1),
    )
    frame = StateFrame("oracle", 4, 0.2, GaussianRenderState(initial))
    renderer = PoseOracle()
    reference = renderer.render(
        frame.with_value(GaussianRenderState(truth)), views, ("rgb", "alpha")
    )
    result = fit_object_pose(
        renderer,
        frame,
        views,
        reference,
        fit_rows=[0],
        steps=160,
        learning_rate=0.02,
        loss_tolerance=1e-10,
    )
    torch.testing.assert_close(
        initial.detach(), torch.eye(4, dtype=torch.float64).repeat(2, 1, 1)
    )
    torch.testing.assert_close(result.object_to_world[1], initial.detach()[1])
    assert initial.grad is None and result.object_to_world.grad_fn is None
    assert result.diagnostics["final_loss"] < result.diagnostics["initial_loss"]
    expected = (result.object_to_world[:, :3] - truth[:, :3]).square().mean().item()
    assert result.diagnostics["final_loss"] == pytest.approx(expected)
    assert (result.stream, result.step, result.time_s) == ("oracle", 4, 0.2)
    assert result.targets == ()
    json.dumps(result.to_dict(), allow_nan=False)
    with pytest.raises(ValueError, match="binding"):
        apply_visual_poses(object(), result, targets=[])
    with pytest.raises(ValueError, match="source frame"):
        fit_object_pose(renderer, frame, views, replace(reference, stream="other"))
    invalid = initial.detach().clone()
    invalid[0, 0, 0] = 2
    with pytest.raises(ValueError, match="non_rigid"):
        fit_object_pose(
            renderer, frame.with_value(GaussianRenderState(invalid)), views, reference
        )


def test_apply_visual_poses_rejects_snapshot_binding():
    target = GaussianTarget("mug", 0)
    layout = GaussianRenderLayout(
        roots=(target,),
        visuals=(GaussianVisual(target, "appearance", 4, 0),),
        differentiable_fields=("object_to_world",),
        channels=("rgb", "alpha"),
    )

    class _FakeNativeCaps:
        outputs = ("rgb", "alpha")
        state_mode = "snapshot"
        gradient_order = 1
        device_type = "cuda"
        supported_dtypes = ("float32",)
        supports_mesh_occlusion = False
        supports_geometry_gradients = True

    class _FakeNativeBinding:
        capabilities = _FakeNativeCaps()

    sim = object()
    snapshot_renderer = GaussianRenderer.__new__(GaussianRenderer)
    snapshot_renderer._binding = _FakeNativeBinding()
    snapshot_renderer._identity = object()
    snapshot_renderer._manager = sim
    snapshot_renderer.layout = layout
    assert isinstance(snapshot_renderer, VisualPoseApplier)
    assert snapshot_renderer.capabilities.state_mode == "snapshot"

    poses = torch.eye(4, dtype=torch.float32).unsqueeze(0)
    estimate = PoseEstimate(
        poses, poses, "snap", 0, 0.0, (target,), {}, snapshot_renderer
    )

    # Rejected both via top-level apply_visual_poses and direct method call.
    with pytest.raises(ValueError, match="snapshot"):
        apply_visual_poses(sim, estimate, targets=[target])
    with pytest.raises(ValueError, match="snapshot"):
        snapshot_renderer.apply_visual_poses(sim, estimate, targets=[target])


def _make_test_bundle(
    tmp_path: Path,
    *,
    scale_status: str = "arbitrary_up_to_scale",
    target_convention: str = "z_up_right_handed",
    include_collider: bool = True,
    include_movable: bool = True,
    uniform_scale: float = 2.0,
) -> SceneBundle:
    ply_path = tmp_path / "bg.ply"
    write_gaussian_ply(
        ply_path,
        positions=np.array([[0.0, 0.0, 0.5]], dtype=np.float32),
        scales=np.array([[0.05, 0.05, 0.05]], dtype=np.float32),
        quaternions=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        opacities=np.array([0.8], dtype=np.float32),
        sh=np.zeros((1, 1, 3), dtype=np.float32),
    )
    obj_ply_path = tmp_path / "mug.ply"
    write_gaussian_ply(
        obj_ply_path,
        positions=np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
        scales=np.array([[0.02, 0.02, 0.02]], dtype=np.float32),
        quaternions=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        opacities=np.array([0.9], dtype=np.float32),
        sh=np.zeros((1, 1, 3), dtype=np.float32),
    )
    mesh_path = tmp_path / "table.obj"
    mesh_path.write_text(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
        encoding="utf-8",
    )

    bg_layer = GaussianLayerRef(
        layer_id="room_bg",
        ply_path=Path("bg.ply"),
        sha256=compute_file_sha256(ply_path),
        point_count=1,
        sh_degree=0,
        role="static_background",
    )
    colliders = (
        (
            CollisionGeometryRef(
                collider_id="room_collider",
                mesh_path=Path("table.obj"),
                sha256=compute_file_sha256(mesh_path),
                provenance="provider_native",
            ),
        )
        if include_collider
        else ()
    )
    movables = ()
    if include_movable:
        obj_pose = (
            (1.0, 0.0, 0.0, 0.5),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.25),
            (0.0, 0.0, 0.0, 1.0),
        )
        movables = (
            SceneObjectProposal(
                object_uid="mug_phys",
                layer=GaussianLayerRef(
                    layer_id="mug_phys_gs",
                    ply_path=Path("mug.ply"),
                    sha256=compute_file_sha256(obj_ply_path),
                    point_count=1,
                    sh_degree=0,
                    role="movable_object",
                ),
                collider=CollisionGeometryRef(
                    collider_id="mug_mesh",
                    mesh_path=Path("table.obj"),
                    sha256=compute_file_sha256(mesh_path),
                    provenance="provider_native",
                ),
                initial_pose_4x4=obj_pose,
                mass_kg=0.35,
                friction=0.6,
            ),
            SceneObjectProposal(
                object_uid="mug_vis",
                layer=GaussianLayerRef(
                    layer_id="mug_vis_gs",
                    ply_path=Path("mug.ply"),
                    sha256=compute_file_sha256(obj_ply_path),
                    point_count=1,
                    sh_degree=0,
                    role="movable_object",
                ),
                collider=None,
                initial_pose_4x4=obj_pose,
            ),
        )

    # 90-degree rotation around +Z + translation (1, 2, 3) + uniform scale.
    rot_z90 = ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    return SceneBundle(
        bundle_id="test_bundle",
        root_dir=tmp_path,
        provenance=SceneProvenance(
            provider="local",
            model_version="1.0",
            license="Apache-2.0",
            created_at="2026-01-01T00:00:00Z",
        ),
        calibration=SceneCalibration(
            source_convention="z_up_right_handed",
            target_convention=target_convention,  # type: ignore[arg-type]
            scale_status=scale_status,  # type: ignore[arg-type]
            uniform_scale=uniform_scale,
            rotation_3x3=rot_z90,
            translation_3=(1.0, 2.0, 3.0),
        ),
        layers=(bg_layer,),
        colliders=colliders,
        movable_objects=movables,
    )


class _MockSimManager:
    def __init__(self, num_envs: int = 2) -> None:
        self.num_envs = num_envs
        self.visual_cfgs: dict[str, Any] = {}
        self.rigid_cfgs: dict[str, Any] = {}

    def add_visual_object(self, cfg: Any) -> Any:
        self.visual_cfgs[cfg.uid] = cfg
        return {"kind": "visual", "cfg": cfg}

    def add_rigid_object(self, cfg: Any) -> Any:
        self.rigid_cfgs[cfg.uid] = cfg
        return {"kind": "rigid", "cfg": cfg}


def _stub_sim_cfgs():
    @dataclass
    class _VisualObjectCfg:
        uid: str
        init_local_pose: Any
        body_scale: tuple[float, float, float]
        visuals: Any

    @dataclass
    class _GaussianSplatCfg:
        file_path: str

    @dataclass
    class _MeshCfg:
        fpath: str

    @dataclass
    class _MassPropertiesCfg:
        mass: float | None = None

    @dataclass
    class _RigidBodyMaterialCfg:
        static_friction: float | None = None
        dynamic_friction: float | None = None

    @dataclass
    class _RigidBodyPhysicsCfg:
        mass_props: Any = None
        material_props: Any = None

    @dataclass
    class _RigidObjectCfg:
        uid: str
        init_local_pose: Any
        body_scale: tuple[float, float, float]
        body_type: str
        shape: Any
        render_enabled: bool = True
        visuals: Any = None
        attrs: Any = None

    return (
        _VisualObjectCfg,
        _GaussianSplatCfg,
        _RigidObjectCfg,
        _MeshCfg,
        _RigidBodyPhysicsCfg,
        _MassPropertiesCfg,
        _RigidBodyMaterialCfg,
    )


def test_load_scene_bundle_r1_guardrail_and_calibration(tmp_path, monkeypatch):
    sim = _MockSimManager(num_envs=2)
    uncalibrated = _make_test_bundle(tmp_path, scale_status="arbitrary_up_to_scale")

    # R1: refuses uncalibrated physics ingestion by default without touching sim.
    with pytest.raises(ValueError, match="arbitrary_up_to_scale"):
        load_scene_bundle(sim, uncalibrated)
    assert not sim.visual_cfgs and not sim.rigid_cfgs

    # R1: refuses wrong target coordinate convention.
    wrong_conv = _make_test_bundle(
        tmp_path,
        scale_status="metric_verified",
        target_convention="y_up_right_handed",
    )
    with pytest.raises(ValueError, match="z_up_right_handed"):
        load_scene_bundle(sim, wrong_conv)

    # Integrity: refuses tampered PLY digest.
    tampered = _make_test_bundle(tmp_path, scale_status="metric_verified")
    (tmp_path / "bg.ply").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256"):
        load_scene_bundle(sim, tampered)

    # Regenerate clean files and verify full ingestion with calibrated bundle.
    calibrated = _make_test_bundle(
        tmp_path, scale_status="metric_verified", uniform_scale=2.0
    )
    monkeypatch.setattr(scene_ingest, "_import_sim_cfgs", _stub_sim_cfgs)

    loaded = load_scene_bundle(sim, calibrated)
    assert loaded.bundle_id == "test_bundle"
    assert loaded.scale_status == "metric_verified"
    assert loaded.approximate_physics_allowed is False
    assert loaded.background_targets == (
        GaussianTarget("room_bg", 0),
        GaussianTarget("room_bg", 1),
    )
    assert loaded.movable_targets == (
        GaussianTarget("mug_vis", 0),
        GaussianTarget("mug_vis", 1),
    )
    assert loaded.visual_targets == loaded.background_targets + loaded.movable_targets
    assert loaded.collider_uids == ("room_collider",)
    assert set(loaded.visual_objects) == {"room_bg", "mug_vis"}
    assert set(loaded.rigid_objects) == {"room_collider", "mug_phys"}

    # Background visual and static collider share identical calibrated pose & scale.
    bg_cfg = sim.visual_cfgs["room_bg"]
    col_cfg = sim.rigid_cfgs["room_collider"]
    assert bg_cfg.body_scale == (2.0, 2.0, 2.0)
    assert col_cfg.body_scale == (2.0, 2.0, 2.0)
    assert col_cfg.body_type == "kinematic"
    assert col_cfg.render_enabled is False
    np.testing.assert_allclose(bg_cfg.init_local_pose, col_cfg.init_local_pose)
    np.testing.assert_allclose(bg_cfg.init_local_pose[:3, 3], [1.0, 2.0, 3.0])

    # Movable object pose = [R_c @ R_o, s * (R_c @ t_o) + t_c]:
    # t_o = [0.5, 0, 0.25], R_c = rot_z(+90 deg) -> R_c @ t_o = [0, 0.5, 0.25]
    # s * (R_c @ t_o) + t_c = 2 * [0, 0.5, 0.25] + [1, 2, 3] = [1, 3, 3.5]
    phys_cfg = sim.rigid_cfgs["mug_phys"]
    assert phys_cfg.body_type == "dynamic"
    assert phys_cfg.body_scale == (2.0, 2.0, 2.0)
    assert phys_cfg.attrs.mass_props.mass == pytest.approx(0.35)
    assert phys_cfg.attrs.material_props.dynamic_friction == pytest.approx(0.6)
    np.testing.assert_allclose(phys_cfg.init_local_pose[:3, 3], [1.0, 3.0, 3.5])
    np.testing.assert_allclose(
        sim.visual_cfgs["mug_vis"].init_local_pose[:3, 3], [1.0, 3.0, 3.5]
    )

    # Explicit opt-in allows arbitrary_up_to_scale physics ingestion.
    sim_opt = _MockSimManager(num_envs=1)
    uncalibrated_clean = _make_test_bundle(
        tmp_path, scale_status="arbitrary_up_to_scale"
    )
    loaded_opt = load_scene_bundle(
        sim_opt, uncalibrated_clean, allow_approximate_physics=True
    )
    assert loaded_opt.approximate_physics_allowed is True
    assert loaded_opt.collider_uids == ("room_collider",)

    # Visual-only uncalibrated bundle (no colliders or movables) succeeds without opt-in.
    sim_vis = _MockSimManager(num_envs=1)
    visual_only = _make_test_bundle(
        tmp_path,
        scale_status="arbitrary_up_to_scale",
        include_collider=False,
        include_movable=False,
    )
    loaded_vis = load_scene_bundle(sim_vis, visual_only)
    assert loaded_vis.approximate_physics_allowed is False
    assert loaded_vis.collider_uids == ()
    assert loaded_vis.background_targets == (GaussianTarget("room_bg", 0),)
