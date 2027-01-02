# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
"""Source identity, import boundaries, re-exports, and rigid binding contracts."""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch

import gs_world
import gs_world.geometry
from embodichain.compute.geometry.gaussian import (
    batched_transform_gaussian_geometry,
    transform_gaussian_geometry,
)
from embodichain.compute.geometry.lie import se3_exp
import embodichain.lab.gs_world as ec_gs_world
from embodichain.lab.gs_world import (
    ArticulationState,
    BatchedGaussianPointState,
    CameraViews,
    DeformableEntityState,
    DifferentiableDenoiser,
    FieldDecoder,
    HybridRenderState,
    LightState,
    MeshRenderState,
    PinholeViews,
    PointTableBuilder,
    RenderCapabilities,
    RenderImages,
    RenderOptions,
    RigidBodyState,
    SceneBundle,
    StateFrame,
    VisualPoseApplier,
    WorldState,
    apply_visual_poses,
    create_point_renderer,
    create_renderer,
    export_world_state,
    fit_object_pose,
    fit_object_poses_batched,
)
from embodichain.lab.gs_world.gaussian import GaussianRenderer
from embodichain.lab.gs_world.gaussian_types import (
    STANDARD_AOV_CHANNELS,
    GaussianRenderLayout,
    GaussianRenderState,
    GaussianRigidBinding,
    GaussianTarget,
    GaussianViews,
    GaussianVisual,
)
import embodichain.lab.gs_world.gaussian_types as ec_gaussian_types
import embodichain.lab.gs_world.protocols as ec_protocols
import embodichain.lab.gs_world.scene_ingest as ec_scene_ingest
from embodichain.lab.gs_world.tensor import TensorGaussianRenderer, _resolve_sh_degree


def test_contract_import_does_not_load_engines_or_policy():
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from embodichain.lab.gs_world import ("
                "StateFrame, VisualPoseApplier, WorldState, RigidBodyState, "
                "ArticulationState, DeformableEntityState, LightState, "
                "CameraViews, RenderOptions, RenderImages, RenderCapabilities, "
                "DifferentiableDenoiser, MeshRenderState, HybridRenderState, "
                "create_renderer, export_world_state); "
                "assert 'dexsim' not in sys.modules; "
                "assert 'torch' not in sys.modules"
            ),
        ],
        check=True,
    )


def test_gs_world_reexport_identity():
    assert StateFrame is gs_world.StateFrame
    assert PinholeViews is gs_world.PinholeViews
    assert CameraViews is gs_world.CameraViews
    assert RenderOptions is gs_world.RenderOptions
    assert DifferentiableDenoiser is gs_world.DifferentiableDenoiser
    assert FieldDecoder is gs_world.FieldDecoder
    assert VisualPoseApplier is gs_world.VisualPoseApplier
    assert ec_protocols.CameraViews is gs_world.CameraViews
    assert ec_protocols.RenderOptions is gs_world.RenderOptions
    assert ec_protocols.DifferentiableDenoiser is gs_world.DifferentiableDenoiser
    assert GaussianTarget is gs_world.GaussianTarget
    assert GaussianViews is gs_world.GaussianViews
    assert GaussianRenderLayout is gs_world.GaussianRenderLayout
    assert GaussianRigidBinding is gs_world.GaussianRigidBinding
    assert BatchedGaussianPointState is gs_world.BatchedGaussianPointState
    assert RenderImages is gs_world.RenderImages
    assert RenderCapabilities is gs_world.RenderCapabilities
    assert ec_gaussian_types.RenderImages is gs_world.RenderImages
    assert ec_gaussian_types.RenderCapabilities is gs_world.RenderCapabilities
    assert STANDARD_AOV_CHANNELS is gs_world.STANDARD_AOV_CHANNELS
    assert WorldState is gs_world.WorldState
    assert RigidBodyState is gs_world.RigidBodyState
    assert ArticulationState is gs_world.ArticulationState
    assert DeformableEntityState is gs_world.DeformableEntityState
    assert LightState is gs_world.LightState
    assert MeshRenderState is gs_world.MeshRenderState
    assert HybridRenderState is gs_world.HybridRenderState
    assert PointTableBuilder is gs_world.PointTableBuilder
    assert fit_object_pose is gs_world.fit_object_pose
    assert fit_object_poses_batched is gs_world.fit_object_poses_batched
    assert apply_visual_poses is gs_world.apply_visual_poses
    assert create_renderer is gs_world.create_renderer
    assert create_point_renderer is gs_world.create_point_renderer
    assert SceneBundle is gs_world.SceneBundle
    assert export_world_state is ec_scene_ingest.export_world_state
    assert ec_gs_world.GaussianPointState is gs_world.GaussianPointState
    assert ec_gs_world.GaussianPointTable is gs_world.GaussianPointTable
    assert se3_exp is gs_world.geometry.se3_exp
    assert transform_gaussian_geometry is gs_world.geometry.transform_gaussian_geometry
    assert (
        batched_transform_gaussian_geometry
        is gs_world.geometry.batched_transform_gaussian_geometry
    )


def test_decoder_preserves_identity_and_selects_only_requested_fields():
    frame = StateFrame(
        "execution/one", 2, 0.02, {"q": torch.tensor(3.0, requires_grad=True)}
    )
    decoder = FieldDecoder(
        {
            "q": lambda state: state["q"],
            "unused": lambda _: pytest.fail("Unrequested read"),
        }
    )
    result = decoder.decode(frame, ["q"])
    assert (result.stream, result.step, result.time_s) == (
        frame.stream,
        frame.step,
        frame.time_s,
    )
    result.value["q"].backward()
    assert frame.value["q"].grad.item() == 1
    with pytest.raises(TypeError):
        result.value["extra"] = 0


def test_view_selection_preserves_duplicates_clips_and_gradient_accumulation():
    k = torch.eye(3).repeat(2, 1, 1).requires_grad_()
    views = GaussianViews(
        PinholeViews(
            k,
            torch.eye(4).repeat(2, 1, 1),
            64,
            64,
            near=(0.1, 0.2),
            far=(5.0, 9.0),
            view_ids=("left", "right"),
        ),
        (0, 1),
    )
    selected = views.select([1, 0, 1])
    assert selected.env_ids == (1, 0, 1)
    assert selected.cameras.view_ids == ("right", "left", "right")
    assert selected.cameras.near == (0.2, 0.1, 0.2)
    assert selected.cameras.far == (9.0, 5.0, 9.0)
    selected.cameras.intrinsics.sum().backward()
    torch.testing.assert_close(k.grad[0], torch.ones(3, 3))
    torch.testing.assert_close(k.grad[1], torch.full((3, 3), 2.0))
    with pytest.raises(IndexError):
        views.select([-1])


def test_camera_list_metadata_is_copied_before_selection():
    near = [0.01, 0.2]
    ids = ["a", "b"]
    cameras = PinholeViews(
        torch.eye(3).repeat(2, 1, 1),
        torch.eye(4).repeat(2, 1, 1),
        16,
        16,
        near=near,
        far=[4.0, 8.0],
        view_ids=ids,
    )
    near[0] = 9
    ids[0] = "changed"
    selected = GaussianViews(cameras, (0, 1)).select([1, 0, 1])
    assert selected.cameras.near == (0.2, 0.01, 0.2)
    assert selected.cameras.view_ids == ("b", "a", "b")


def test_layout_visual_lookup():
    t0 = GaussianTarget("obj", 0)
    t1 = GaussianTarget("obj", 1)
    v0 = GaussianVisual(t0, "appearance", 10, 0)
    v1 = GaussianVisual(t1, "appearance", 10, 0)
    v2 = GaussianVisual(t0, "detail", 5, 0)
    layout = GaussianRenderLayout(
        roots=(t0, t1),
        visuals=(v0, v1, v2),
        differentiable_fields=("object_to_world",),
        channels=("rgb", "alpha"),
    )
    assert layout.visual(t0, "appearance") is v0
    assert layout.visual(t1, "appearance") is v1
    assert layout.visual(t0, "detail") is v2
    with pytest.raises(KeyError):
        layout.visual(t1, "detail")
    ambiguous = GaussianRenderLayout(
        roots=(t0,),
        visuals=(v0, GaussianVisual(t0, "appearance", 10, 0)),
        differentiable_fields=("object_to_world",),
        channels=("rgb",),
    )
    with pytest.raises(KeyError):
        ambiguous.visual(t0, "appearance")


def test_rigid_binding_validates_mounts_and_preserves_gradients():
    t0 = GaussianTarget("mug_vis", 0)
    t1 = GaussianTarget("mug_vis", 1)
    layout = GaussianRenderLayout(
        roots=(t0, t1),
        visuals=(
            GaussianVisual(t0, "appearance", 6, 0),
            GaussianVisual(t1, "appearance", 6, 0),
        ),
        differentiable_fields=("object_to_world",),
        channels=("rgb", "alpha"),
    )
    mount = torch.eye(4, dtype=torch.float64)
    mount[:3, 3] = torch.tensor([0.1, -0.2, 0.05], dtype=torch.float64)
    binding = GaussianRigidBinding(
        layout,
        {t0: "mug_body", t1: "mug_body"},
        root_to_body={t0: mount},
    )

    # Non-rigid mount (reflection / scale) must be rejected on construction.
    bad_mount = torch.eye(4, dtype=torch.float64)
    bad_mount[0, 0] = -1.0
    with pytest.raises(ValueError, match="non_rigid"):
        GaussianRigidBinding(
            layout,
            {t0: "mug_body", t1: "mug_body"},
            root_to_body={t0: bad_mount},
        )

    twist0 = torch.tensor(
        [0.05, -0.03, 0.1, 0.12, -0.08, 0.04], dtype=torch.float64, requires_grad=True
    )
    twist1 = torch.tensor(
        [-0.02, 0.06, 0.02, -0.05, 0.09, -0.11],
        dtype=torch.float64,
        requires_grad=True,
    )
    pose0 = se3_exp(twist0)
    pose1 = se3_exp(twist1)
    frame = StateFrame(
        "rigid/bind",
        3,
        0.06,
        {("mug_body", 0): pose0, ("mug_body", 1): pose1},
    )
    state_frame = binding.render_state(frame)
    assert (state_frame.stream, state_frame.step, state_frame.time_s) == (
        "rigid/bind",
        3,
        0.06,
    )
    poses = state_frame.value.object_to_world
    assert poses is not None and poses.shape == (2, 4, 4)
    torch.testing.assert_close(poses[0], pose0 @ mount)
    torch.testing.assert_close(poses[1], pose1)
    poses.square().sum().backward()
    assert twist0.grad is not None and torch.isfinite(twist0.grad).all()
    assert twist1.grad is not None and torch.isfinite(twist1.grad).all()
    assert twist0.grad.abs().sum() > 0 and twist1.grad.abs().sum() > 0

    # Non-rigid incoming body pose or dtype mismatch must fail cleanly.
    bad_pose = torch.eye(4, dtype=torch.float64)
    bad_pose[0, 0] = 2.0
    with pytest.raises(ValueError, match="non_rigid"):
        binding.render_state(
            StateFrame(
                "rigid/bad",
                0,
                0.0,
                {("mug_body", 0): bad_pose, ("mug_body", 1): pose1.detach()},
            )
        )
    with pytest.raises(ValueError, match="Inconsistent device/dtype"):
        binding.render_state(
            StateFrame(
                "rigid/dtype",
                0,
                0.0,
                {
                    ("mug_body", 0): torch.eye(4, dtype=torch.float32),
                    ("mug_body", 1): torch.eye(4, dtype=torch.float64),
                },
            )
        )


def test_tensor_renderer_sh_validation_and_exit_guard():
    for degree in range(4):
        bands = (degree + 1) ** 2
        assert _resolve_sh_degree(torch.zeros((5, bands, 3))) == degree
    with pytest.raises(ValueError, match="shape"):
        _resolve_sh_degree(torch.zeros((5, 3)))
    with pytest.raises(ValueError, match="band count"):
        _resolve_sh_degree(torch.zeros((5, 2, 3)))
    with pytest.raises(ValueError, match="band count"):
        _resolve_sh_degree(torch.zeros((5, 25, 3)))

    class _FailingSession:
        def close(self):
            raise RuntimeError("session close failure")

    renderer = TensorGaussianRenderer.__new__(TensorGaussianRenderer)
    renderer._session = _FailingSession()
    renderer._closed = False

    with pytest.raises(ValueError, match="body boom") as exc_info:
        with renderer:
            raise ValueError("body boom")
    assert renderer._closed is True
    assert any("closing TensorGaussianRenderer" in n for n in exc_info.value.__notes__)

    renderer._closed = False
    with pytest.raises(TypeError, match="GaussianPointState"):
        renderer.render(
            StateFrame("bad", 0, 0.0, object()),
            GaussianViews(
                PinholeViews(
                    torch.eye(3).unsqueeze(0),
                    torch.eye(4).unsqueeze(0),
                    4,
                    4,
                ),
                (0,),
            ),
            ("rgb",),
        )


def test_scene_to_point_converter_delegates_to_point_table_builder(tmp_path):
    from types import SimpleNamespace
    import numpy as np
    from gs_world.rendering.ply_io import write_gaussian_ply
    from embodichain.lab.gs_world.conversion import SceneToPointConverter
    from embodichain.lab.gs_world.gaussian_types import (
        GaussianPointValues,
        GaussianRenderState,
    )

    ply_path = tmp_path / "item.ply"
    pos = np.array([[0.1, -0.2, 0.3], [-0.1, 0.2, 0.4]], dtype=np.float32)
    scl = np.array([[0.05, 0.06, 0.07], [0.04, 0.05, 0.06]], dtype=np.float32)
    quat = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    opa = np.array([0.6, 0.8], dtype=np.float32)
    sh = np.zeros((2, 1, 3), dtype=np.float32)
    write_gaussian_ply(ply_path, pos, scl, quat, opa, sh)

    t0 = GaussianTarget("obj", 0)
    t1 = GaussianTarget("obj", 1)
    v0 = GaussianVisual(t0, "appearance", 2, 0)
    v1 = GaussianVisual(t1, "appearance", 2, 0)
    layout = GaussianRenderLayout(
        roots=(t0, t1),
        visuals=(v0, v1),
        differentiable_fields=("object_to_world",),
        channels=("rgb", "alpha"),
    )

    class _FakeHandle:
        def __init__(self) -> None:
            self.gaussian_desc = SimpleNamespace(
                source_path=str(ply_path),
                color_gain=(1.0, 1.0, 1.0),
                opacity_gain=1.0,
                visible=True,
            )

        def get_resource_id(self) -> str:
            return "res_item"

        def get_data_metadata(self) -> dict:
            return {
                "host_data_available": True,
                "parent_node_count": 0,
                "leaf_node_count": 2,
            }

        def get_data(self, fields, nodes) -> dict:
            return {"positions": pos, "scales": scl, "quats": quat}

        def get_world_pose(self) -> np.ndarray:
            return np.eye(4, dtype=np.float32)

    handle0, handle1 = _FakeHandle(), _FakeHandle()
    validate_calls = 0

    class _FakeSceneRenderer:
        def __init__(self) -> None:
            self.layout = layout
            self._identity = object()
            self._managed_records = (
                SimpleNamespace(handle=handle0, element_index=0),
                SimpleNamespace(handle=handle1, element_index=0),
            )
            self._binding = SimpleNamespace(
                layout=SimpleNamespace(
                    visuals=(
                        SimpleNamespace(root_index=0),
                        SimpleNamespace(root_index=1),
                    )
                )
            )
            self._baseline_instances = {
                v0: {
                    "color_gain": np.array([1.0, 0.5, 0.25], dtype=np.float32),
                    "opacity_gain": np.array(0.5, dtype=np.float32),
                    "visible": True,
                },
                v1: {
                    "color_gain": np.array([1.0, 1.0, 1.0], dtype=np.float32),
                    "opacity_gain": np.array(1.0, dtype=np.float32),
                    "visible": False,
                },
            }

        def snapshot(self):
            return self

        def validate(self) -> None:
            nonlocal validate_calls
            validate_calls += 1

        def initial_attributes(self, visual, *, device="cpu") -> GaussianPointValues:
            return GaussianPointValues(
                sh=torch.tensor(sh, dtype=torch.float32, device=device),
                opacities=torch.tensor(opa, dtype=torch.float32, device=device),
            )

        def initial_visual_to_object(self, visual, *, device="cpu") -> torch.Tensor:
            return torch.eye(4, dtype=torch.float32, device=device)

    fake_renderer = _FakeSceneRenderer()
    converter = SceneToPointConverter(
        fake_renderer, device="cpu", sharing={"sh": [(v0, v1)]}
    )
    assert converter.tables[v0].sh is converter.tables[v1].sh
    assert converter.tables[v0].positions is not converter.tables[v1].positions
    assert converter.asset_digests[v0] == converter.asset_digests[v1]

    poses = torch.eye(4, dtype=torch.float32).repeat(2, 1, 1)
    poses[0, 0, 3] = 0.5
    poses[1, 1, 3] = -0.25
    frame = StateFrame("conv", 1, 0.05, GaussianRenderState(poses))

    pts = converter.to_points(frame)
    batched = converter.to_batched_points(frame)
    assert validate_calls == 2
    assert pts.value.binding_identity is fake_renderer._identity
    assert batched.value.binding_identity is fake_renderer._identity
    assert batched.value.positions.shape == (2, 2, 3)
    torch.testing.assert_close(
        pts.value.tables[0].positions, batched.value.positions[0]
    )
    torch.testing.assert_close(
        pts.value.tables[1].positions, batched.value.positions[1]
    )
    # Env 0 opacity scaled by 0.5; Env 1 hidden -> opacity 0.
    torch.testing.assert_close(
        pts.value.tables[0].opacities, torch.tensor(opa * 0.5, dtype=torch.float32)
    )
    torch.testing.assert_close(
        pts.value.tables[1].opacities, torch.zeros(2, dtype=torch.float32)
    )


def test_tensor_and_gaussian_renderer_options_and_capabilities():
    tensor_renderer = TensorGaussianRenderer.__new__(TensorGaussianRenderer)
    tensor_renderer._session = object()
    tensor_renderer._closed = False

    tcaps = tensor_renderer.capabilities
    assert isinstance(tcaps, RenderCapabilities)
    assert tcaps.input_representation == "gaussian_points"
    assert tcaps.supports_deformable_refit is True
    assert "intrinsics" in tcaps.differentiable_fields

    k = torch.eye(3).unsqueeze(0)
    w2o = torch.eye(4).unsqueeze(0)
    pinhole_views = GaussianViews(PinholeViews(k, w2o, 8, 8), (0,))
    empty_points = StateFrame("opts", 0, 0.0, ec_gs_world.GaussianPointState({}))

    with pytest.raises(TypeError, match="RenderOptions"):
        tensor_renderer.render(empty_points, pinhole_views, ("rgb",), options="bad")  # type: ignore[arg-type]
    for bad_opts in (
        RenderOptions(spp=4),
        RenderOptions(enable_restir=True),
        RenderOptions(enable_param_space_restir=True),
        RenderOptions(adjoint_seed=11),
    ):
        with pytest.raises(ValueError):
            tensor_renderer.render(
                empty_points, pinhole_views, ("rgb",), options=bad_opts
            )

    # Non-pinhole or rolling-shutter CameraViews are explicitly rejected.
    radtan_views = GaussianViews(
        CameraViews(k, w2o, 8, 8, camera_model="opencv_radtan"), (0,)
    )
    with pytest.raises(ValueError, match="pinhole"):
        tensor_renderer.render(empty_points, radtan_views, ("rgb",))

    shutter_views = GaussianViews(
        CameraViews(k, w2o, 8, 8, shutter_end_world_to_optical=w2o), (0,)
    )
    with pytest.raises(ValueError, match="rolling-shutter"):
        tensor_renderer.render(empty_points, shutter_views, ("rgb",))

    # Default RenderOptions and pinhole CameraViews pass option/camera validation
    # and advance cleanly to point-table membership validation.
    pinhole_cam_views = GaussianViews(CameraViews(k, w2o, 8, 8), (0,))
    with pytest.raises(ValueError, match="Missing point tables"):
        tensor_renderer.render(
            empty_points,
            pinhole_cam_views,
            ("rgb",),
            options=RenderOptions(),
        )

    # Managed GaussianRenderer capabilities and RenderOptions validation.
    target = GaussianTarget("obj", 0)
    layout = GaussianRenderLayout(
        roots=(target,),
        visuals=(GaussianVisual(target, "appearance", 2, 0),),
        differentiable_fields=("object_to_world", "intrinsics"),
        channels=("rgb", "alpha"),
    )

    class _FakeNativeCaps:
        outputs = ("rgb", "alpha")
        state_mode = "live"
        gradient_order = 1
        device_type = "cuda"
        supported_dtypes = ("float32",)
        supports_mesh_occlusion = False
        supports_geometry_gradients = True

    class _FakeNativeBinding:
        capabilities = _FakeNativeCaps()

        def initial_object_to_world(self, device="cpu"):
            return torch.eye(4, device=device).unsqueeze(0)

    gaussian_renderer = GaussianRenderer.__new__(GaussianRenderer)
    gaussian_renderer._binding = _FakeNativeBinding()
    gaussian_renderer._identity = object()
    gaussian_renderer._arena_names = ("arena_0",)
    gaussian_renderer.layout = layout

    gcaps = gaussian_renderer.capabilities
    assert isinstance(gcaps, RenderCapabilities)
    assert gcaps.input_representation == "managed_scene"

    gs_frame = StateFrame("gs", 0, 0.0, GaussianRenderState())
    with pytest.raises(TypeError, match="RenderOptions"):
        gaussian_renderer.render(gs_frame, pinhole_views, ("rgb",), options=123)  # type: ignore[arg-type]
    for bad_opts in (
        RenderOptions(spp=2),
        RenderOptions(enable_restir=True),
        RenderOptions(enable_param_space_restir=True),
        RenderOptions(adjoint_seed=5),
    ):
        with pytest.raises(ValueError):
            gaussian_renderer.render(
                gs_frame, pinhole_views, ("rgb",), options=bad_opts
            )

    with pytest.raises(ValueError, match="pinhole"):
        gaussian_renderer.render(
            gs_frame,
            GaussianViews(CameraViews(k, w2o, 8, 8, camera_model="fisheye_kb4"), (0,)),
            ("rgb",),
            options=RenderOptions(),
        )
    with pytest.raises(ValueError, match="rolling-shutter"):
        gaussian_renderer.render(
            gs_frame, shutter_views, ("rgb",), options=RenderOptions()
        )
    with pytest.raises(ValueError, match="Unknown environment"):
        gaussian_renderer.render(
            gs_frame,
            GaussianViews(CameraViews(k, w2o, 8, 8), (3,)),
            ("rgb",),
            options=RenderOptions(),
        )
