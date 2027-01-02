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
# ----------------------------------------------------------------------------,

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.sensors import (
    BaseSensor,
    Camera,
    SensorCfg,
    CameraCfg,
    StereoCamera,
    StereoCameraCfg,
)
from embodichain.lab.sim.sensors.stereo import PairCameraView
from embodichain.lab.sim.sensors._camera_group_pool import (
    _CameraGroupLease,
    _CameraGroupSlice,
)
from embodichain.lab.sim.objects import Articulation
from embodichain.lab.sim.cfg import ArticulationCfg, DenoisingCfg, RenderCfg
from embodichain.data import get_data_path
from scripts.tutorials.sim.create_sensor import create_sensor as create_tutorial_sensor

FULL_NUM_ENVS = 4
FULL_WIDTH = 640
FULL_HEIGHT = 480
SMOKE_NUM_ENVS = 1
SMOKE_WIDTH = 160
SMOKE_HEIGHT = 120
ART_PATH = "SlidingBoxDrawer/SlidingBoxDrawer.urdf"


class CameraTest:
    def setup_simulation(
        self,
        sim_device,
        renderer="hybrid",
        num_envs=FULL_NUM_ENVS,
        width=FULL_WIDTH,
        height=FULL_HEIGHT,
        enable_auxiliary_data=True,
    ):
        # Setup SimulationManager
        config = SimulationManagerCfg(
            headless=True,
            device=sim_device,
            render_cfg=RenderCfg(renderer=renderer),
            num_envs=num_envs,
        )
        self.sim = SimulationManager(config)
        # Create batch of cameras
        cfg_dict = {
            "sensor_type": "Camera",
            "width": width,
            "height": height,
            "enable_mask": enable_auxiliary_data,
            "enable_depth": enable_auxiliary_data,
            "enable_normal": enable_auxiliary_data,
            "enable_position": enable_auxiliary_data,
        }
        cfg = SensorCfg.from_dict(cfg_dict)
        self.camera: Camera = self.sim.add_sensor(cfg)
        self.sim.prepare()

    def test_get_data(self):

        self.camera.update()

        # Get data from the camera
        data = self.camera.get_data()

        # Check if data is a dictionary
        assert isinstance(data, TensorDict), "Camera data should be a TensorDict"

        # Check if all expected keys are present
        for key in self.camera.SUPPORTED_DATA_TYPES:
            assert key in data, f"Missing key in camera data: {key}"

        # Check if the data shape matches the expected shape
        assert data["color"].shape == (
            FULL_NUM_ENVS,
            FULL_HEIGHT,
            FULL_WIDTH,
            4,
        ), "RGB data shape mismatch"
        assert data["depth"].shape == (
            FULL_NUM_ENVS,
            FULL_HEIGHT,
            FULL_WIDTH,
        ), "Depth data shape mismatch"
        assert data["normal"].shape == (
            FULL_NUM_ENVS,
            FULL_HEIGHT,
            FULL_WIDTH,
            3,
        ), "Normal data shape mismatch"
        assert data["position"].shape == (
            FULL_NUM_ENVS,
            FULL_HEIGHT,
            FULL_WIDTH,
            3,
        ), "Position data shape mismatch"
        assert data["mask"].shape == (
            FULL_NUM_ENVS,
            FULL_HEIGHT,
            FULL_WIDTH,
        ), "Mask data shape mismatch"

        # Check if the data types are correct
        assert data["color"].dtype == torch.uint8, "Color data type mismatch"
        assert data["depth"].dtype == torch.float32, "Depth data type mismatch"
        assert data["normal"].dtype == torch.float32, "Normal data type mismatch"
        assert data["position"].dtype == torch.float32, "Position data type mismatch"
        assert data["mask"].dtype == torch.int32, "Mask data type mismatch"

    def test_attach_to_parent(self):
        art_path = get_data_path(ART_PATH)
        assert os.path.isfile(art_path)

        cfg_dict = {"fpath": art_path}
        self.art: Articulation = self.sim.add_articulation(
            cfg=ArticulationCfg.from_dict(cfg_dict)
        )
        self.sim.prepare()
        self.camera: Camera = self.sim.add_sensor(
            sensor_cfg=CameraCfg(
                uid="test",
                extrinsics=CameraCfg.ExtrinsicsCfg(
                    parent="handle_xpos", pos=(0.1, 0.2, 0.3)
                ),
            )
        )
        assert self.camera.is_attached
        for view, articulation in zip(
            self.camera._entities, self.art._entities, strict=True
        ):
            parent = articulation.get_render_body("handle_xpos").render_node()
            assert (
                view.get_node().path_name().rsplit("/", maxsplit=1)[0]
                == parent.path_name()
            )
        expected_pose = self.camera.cfg.extrinsics.transformation.unsqueeze(0).repeat(
            self.camera.num_instances, 1, 1
        )
        torch.testing.assert_close(
            self.camera.get_local_pose(to_matrix=True).cpu(), expected_pose
        )

    def teardown_method(self):
        """Clean up resources after each test method."""
        if (
            hasattr(self, "camera")
            and getattr(self.camera, "uid", None) is not None
            and hasattr(self, "sim")
        ):
            self.sim.remove_asset(self.camera.uid)
        if hasattr(self, "sim"):
            self.sim.close()

        import gc

        gc.collect()


class TestCameraHybridCUDA(CameraTest):
    def setup_method(self):

        self.setup_simulation("cuda", renderer="hybrid")


def test_create_sensor_tutorial_preserves_attached_camera_view() -> None:
    """Keep the wrist-camera view stable after the xyzw convention migration."""
    sim = MagicMock()

    create_tutorial_sensor(sim, SimpleNamespace(attach_sensor=True))

    cfg = sim.add_sensor.call_args.kwargs["sensor_cfg"]
    expected_rotation = torch.tensor(
        [
            [0.579228, 0.573576, 0.579228],
            [0.405580, -0.819152, 0.405580],
            [0.707107, 0.0, -0.707107],
        ],
        dtype=torch.float32,
    )
    assert cfg.extrinsics.parent == "ee_link"
    torch.testing.assert_close(
        cfg.extrinsics.transformation[:3, :3],
        expected_rotation,
        atol=1.0e-6,
        rtol=1.0e-6,
    )


@pytest.mark.parametrize(
    ("sim_device", "renderer"),
    [("cpu", "hybrid"), ("cpu", "fast-rt"), ("cuda", "fast-rt"), ("cuda", "rt")],
)
def test_camera_backend_smoke(sim_device, renderer):
    """Check that each remaining backend/device pair renders a color frame."""
    test = CameraTest()
    test.setup_simulation(
        sim_device,
        renderer,
        num_envs=SMOKE_NUM_ENVS,
        width=SMOKE_WIDTH,
        height=SMOKE_HEIGHT,
        enable_auxiliary_data=False,
    )
    try:
        test.camera.update()
        data = test.camera.get_data()
        assert data["color"].shape == (SMOKE_NUM_ENVS, SMOKE_HEIGHT, SMOKE_WIDTH, 4)
    finally:
        test.teardown_method()


@pytest.mark.parametrize("sim_device", ["cpu", "cuda"])
def test_camera_group_capacity_follows_native_renderer(sim_device: str) -> None:
    """The 65th Arena view uses one RT group or multiple Hybrid groups."""
    import dexsim
    from dexsim.types import Renderer

    test = CameraTest()
    test.setup_simulation(
        sim_device,
        renderer="fast-rt",
        num_envs=65,
        width=64,
        height=64,
        enable_auxiliary_data=False,
    )
    try:
        renderer = dexsim.get_world_config().renderer
        native_group = test.sim.get_world().create_camera_group([64, 64], 65, True)
        if renderer == Renderer.HYBRID:
            assert native_group is None
            assert len(test.camera.group_ids) == 3
        else:
            assert native_group is not None
            assert len(test.camera.group_ids) == 1
            assert test.camera.group_id == test.camera.group_ids[0]
        if len(test.camera.group_ids) > 1:
            with pytest.raises(ValueError, match="all of its group IDs"):
                test.sim.render_camera_group([test.camera.group_ids[0]])
        test.sim.render_camera_group(list(test.camera.group_ids))
        test.camera.update(fetch_only=True)
        assert test.camera.get_data()["color"].shape == (65, 64, 64, 4)
        assert test.camera.get_capture_metadata() is not None
    finally:
        test.teardown_method()


@pytest.mark.gpu
@pytest.mark.no_sim
def test_cpu_camera_copy_keeps_previous_frame() -> None:
    """Completed CPU images retain their pixels after the GPU buffer changes."""
    camera = object.__new__(Camera)
    camera.device = torch.device("cpu")
    camera.cfg = CameraCfg(uid="pinned", width=2, height=2, enable_depth=True)
    camera._data_buffer = TensorDict({}, batch_size=[2], device="cpu")
    camera._pending_capture_metadata = None
    camera._owner_ref = lambda: None
    color = torch.full((2, 2, 2, 4), 11, dtype=torch.uint8, device="cuda")
    depth = torch.full((2, 2, 2), 1.0, device="cuda")
    group = MagicMock()
    group.get_rgb_gpu_buffer.return_value = color
    group.get_depth_gpu_buffer.return_value = depth
    camera._camera_lease = _CameraGroupLease(
        0, "pinned", (_CameraGroupSlice(SimpleNamespace(native=group), 0, 2),)
    )

    camera.update(fetch_only=True)
    first_color = camera.get_data()["color"]
    first_depth = camera.get_data()["depth"]
    assert first_color.is_pinned() and first_depth.is_pinned()
    color.fill_(22)
    depth.fill_(2.0)
    camera.update(fetch_only=True)
    assert camera.get_data()["color"][0, 0, 0, 0].item() == 22
    assert camera.get_data()["depth"][0, 0, 0].item() == 2.0
    assert first_color[0, 0, 0, 0].item() == 11
    assert first_depth[0, 0, 0].item() == 1.0


def test_camera_parent_attachment_cpu() -> None:
    """Attach a camera to a materialized articulation link on the CPU backend."""
    test = CameraTest()
    test.setup_simulation(
        "cpu",
        renderer="hybrid",
        num_envs=SMOKE_NUM_ENVS,
        width=SMOKE_WIDTH,
        height=SMOKE_HEIGHT,
        enable_auxiliary_data=False,
    )
    try:
        test.test_attach_to_parent()
    finally:
        test.teardown_method()


@pytest.mark.no_sim
@pytest.mark.parametrize("stereo", [False, True])
def test_camera_attachment_reapplies_parent_relative_extrinsics(
    monkeypatch: pytest.MonkeyPatch, stereo: bool
) -> None:
    """Every view attaches to its own arena node before resetting its local pose."""
    cfg_type = StereoCameraCfg if stereo else CameraCfg
    camera_type = StereoCamera if stereo else Camera
    camera = object.__new__(camera_type)
    camera.cfg = cfg_type(
        uid="wrist_camera",
        extrinsics=CameraCfg.ExtrinsicsCfg(parent="wrist", pos=(0.1, 0.2, 0.3)),
    )
    camera.num_instances = 2
    camera._is_attached = False
    if stereo:
        camera._half_baseline = camera.cfg.left_to_right[:3, 3] * 0.5
    views = [
        [MagicMock(spec=["attach_node"]) for _ in range(2 if stereo else 1)]
        for _ in range(2)
    ]
    camera._entities = [
        PairCameraView(*pair, camera.cfg.left_to_right.numpy()) if stereo else pair[0]
        for pair in views
    ]
    nodes = [object(), object()]

    def check_poses(poses: torch.Tensor, *, rows: list[int] | None, frame: str) -> None:
        assert rows is None and frame == "local"
        for node, pair in zip(nodes, views, strict=True):
            for view in pair:
                view.attach_node.assert_called_once_with(node)
        expected = camera.cfg.extrinsics.transformation.repeat(2, 1, 1)
        if stereo:
            expected = expected.repeat(2, 1, 1)
            expected[:2, 0, 3] -= 0.025
            expected[2:, 0, 3] += 0.025
        torch.testing.assert_close(poses, expected)

    batch = MagicMock()
    batch.apply_pose.side_effect = check_poses
    monkeypatch.setattr(Camera, "_batch", batch)
    assert not camera.is_attached
    camera.attach_to_parent_nodes(nodes)

    assert camera.is_attached
    batch.apply_pose.assert_called_once()


@pytest.mark.no_sim
@pytest.mark.parametrize("stereo", [False, True])
def test_camera_parent_config_does_not_imply_attachment(
    monkeypatch: pytest.MonkeyPatch, stereo: bool
) -> None:
    """Attachment state reflects actual reparenting, not merely configuration."""
    monkeypatch.setattr(
        BaseSensor,
        "__init__",
        lambda self, config, device, *, num_instances: setattr(self, "cfg", config),
    )
    cfg_type = StereoCameraCfg if stereo else CameraCfg
    camera_type = StereoCamera if stereo else Camera
    monkeypatch.setattr(Camera, "reset", lambda self: None)
    owner = MagicMock(num_envs=1)
    camera = camera_type(
        cfg_type(extrinsics=CameraCfg.ExtrinsicsCfg(parent="wrist")), owner=owner
    )
    owner.get_env.assert_called_once_with(0)
    assert not camera.is_attached


@pytest.mark.no_sim
@pytest.mark.parametrize("parent_count", [0, 1, 3])
def test_camera_attachment_rejects_mismatched_parent_count(parent_count: int) -> None:
    camera = object.__new__(Camera)
    camera.num_instances = 2
    camera._entities = [MagicMock(spec=["attach_node"]) for _ in range(2)]
    camera._is_attached = False
    camera.reset = MagicMock()

    with pytest.raises(RuntimeError, match="parent nodes for 2 camera instances"):
        camera.attach_to_parent_nodes([object() for _ in range(parent_count)])

    assert not camera.is_attached
    camera.reset.assert_not_called()
    for view in camera._entities:
        view.attach_node.assert_not_called()


@pytest.mark.no_sim
def test_camera_attachment_rejects_missing_node_before_reparenting() -> None:
    camera = object.__new__(Camera)
    camera.num_instances = 2
    camera._entities = [MagicMock(spec=["attach_node"]) for _ in range(2)]
    camera._is_attached = False

    with pytest.raises(ValueError, match="parent node in every arena"):
        camera.attach_to_parent_nodes([object(), None])

    assert not camera.is_attached
    for view in camera._entities:
        view.attach_node.assert_not_called()


if __name__ == "__main__":
    test = TestCameraHybridCUDA()
    test.setup_method()
    test.test_attach_to_parent()


@pytest.mark.no_sim
@pytest.mark.parametrize("stereo", [False, True])
def test_camera_detaches_all_views_before_parent_removal(stereo: bool) -> None:
    camera = object.__new__(StereoCamera if stereo else Camera)
    camera._is_attached = True
    views = [MagicMock() for _ in range(4 if stereo else 2)]
    camera._entities = (
        [PairCameraView(*views[i : i + 2], np.eye(4)) for i in (0, 2)]
        if stereo
        else views
    )

    camera._detach_from_parent_nodes()

    assert not camera.is_attached
    for view in views:
        view.get_node.return_value.detach_parent.assert_called_once_with()


@pytest.mark.gpu
@pytest.mark.parametrize("stereo", [False, True])
@pytest.mark.parametrize("input_device", ["cpu", "cuda:0"])
def test_camera_native_batch_selection_reset_and_owned_reads(stereo, input_device):
    """Public methods preserve selected rows, stereo calibration and snapshots."""
    import math
    from embodichain.lab.sim.cfg import DenoisingCfg

    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=3,
            device="cuda:0",
            render_cfg=RenderCfg(
                renderer="hybrid",
                denoising=DenoisingCfg(window="optix", offscreen="optix"),
            ),
        )
    )
    try:
        cfg_type = StereoCameraCfg if stereo else CameraCfg
        cfg = cfg_type(
            uid="batch_camera", width=32, height=32, intrinsics=(40, 42, 16, 15)
        )
        camera = sim.add_sensor(cfg)
        assert not sim._spawn_scene.builder.is_finalized
        sim.prepare()
        initial = torch.eye(4, device=sim.device).repeat(3, 1, 1)
        initial[:, 2, 3] = 2
        camera.set_local_pose(initial)
        snapshot = camera.get_local_pose(to_matrix=True)
        rows = torch.tensor([2, 0], device=input_device)
        angle = 0.37
        quaternion = [0, 0, math.sin(angle / 2), math.cos(angle / 2)]
        values = torch.tensor(
            [[0.2, 0.1, 3, *quaternion], [-0.2, 0, 4, *quaternion]], device=input_device
        )
        camera.set_local_pose(values, env_ids=rows)
        expected = initial.clone()
        rotation = torch.tensor(
            [
                [math.cos(angle), -math.sin(angle), 0],
                [math.sin(angle), math.cos(angle), 0],
                [0, 0, 1],
            ],
            device=sim.device,
        )
        expected[[2, 0], :3, :3] = rotation
        expected[[2, 0], :3, 3] = values[:, :3].to(sim.device)
        torch.testing.assert_close(camera.get_local_pose(to_matrix=True), expected)
        torch.testing.assert_close(camera.get_arena_pose(to_matrix=True), expected)
        if stereo:
            left_eye, right_eye = camera.get_left_right_arena_pose()
            torch.testing.assert_close(
                right_eye[:, :3, 3] - left_eye[:, :3, 3], 0.05 * expected[:, :3, 0]
            )
        torch.testing.assert_close(snapshot, initial)
        # Row -1 aliases row 2, so its last pose must win for both eyes.
        camera.set_local_pose(expected[[1, 2, 0]], env_ids=[-1, 0, 2])
        torch.testing.assert_close(
            camera.get_local_pose(to_matrix=True), expected[[2, 1, 0]]
        )
        left = torch.tensor(
            [[50.0, 54.0, 14.0, 13.0], [60.0, 64.0, 15.0, 12.0]], device=input_device
        )
        if stereo:
            right = torch.tensor(
                [[70.0, 0, 12], [0, 72.0, 11], [0, 0, 1]], device=input_device
            )
            camera.set_intrinsics(left, right_intrinsics=right, env_ids=rows)
            left_k, right_k = camera.get_intrinsics()
            torch.testing.assert_close(
                right_k[[2, 0]], right.to(sim.device).expand(2, 3, 3)
            )
            before = (left_k.clone(), right_k.clone())
            bad_right = right.clone()
            bad_right[0, 0] = 0
            with pytest.raises(ValueError):
                camera.set_intrinsics(left, right_intrinsics=bad_right, env_ids=rows)
            for actual, saved in zip(camera.get_intrinsics(), before):
                torch.testing.assert_close(actual, saved)
        else:
            camera.set_intrinsics(left, env_ids=rows)
            left_k = camera.get_intrinsics()
        torch.testing.assert_close(left_k[[2, 0], 0, 0], left[:, 0].to(sim.device))
        assert left_k[1, 0, 0] == 40
        camera.set_local_pose(
            torch.empty((0, 7), device=input_device), env_ids=rows[:0]
        )
        camera.set_intrinsics(left[:0], env_ids=rows[:0])
        camera.reset(env_ids=rows)
        restored = camera.get_local_pose(to_matrix=True)
        torch.testing.assert_close(restored[1], initial[1])
        optical_to_gl = torch.diag(
            torch.tensor([1.0, -1.0, -1.0, 1.0], device=sim.device)
        )
        torch.testing.assert_close(restored[[2, 0]], optical_to_gl.expand(2, 4, 4))
        current_k = camera.get_intrinsics()[0] if stereo else camera.get_intrinsics()
        torch.testing.assert_close(current_k, left_k)
        camera.set_intrinsics(
            torch.tensor([40.0, 42.0, 16.0, 15.0], device=input_device)
        )
        for selection, expected_focal in (
            ([1, 1], [40.0, 60.0, 40.0]),
            ([-1, 0], [60.0, 60.0, 50.0]),
        ):
            camera.set_intrinsics(
                left, env_ids=torch.tensor(selection, device=input_device)
            )
            matrices = camera.get_intrinsics()
            for matrix in matrices if stereo else (matrices,):
                torch.testing.assert_close(
                    matrix[:, 0, 0], torch.tensor(expected_focal, device=sim.device)
                )
        # Full-batch vector intrinsics can also specify a different focal length per eye.
        full_left = torch.cat((left, left[:1]))
        if stereo:
            full_right = full_left + 1
            camera.set_intrinsics(full_left, right_intrinsics=full_right)
            left_k, right_k = camera.get_intrinsics()
            torch.testing.assert_close(
                right_k[:, 0, 0], full_right[:, 0].to(sim.device)
            )
        else:
            camera.set_intrinsics(full_left)
            left_k = camera.get_intrinsics()
        torch.testing.assert_close(left_k[:, 0, 0], full_left[:, 0].to(sim.device))
    finally:
        sim.close()


@pytest.mark.gpu
@pytest.mark.parametrize("stereo", [False, True])
def test_batched_camera_depth_matches_known_geometry(stereo):
    """Rendered depth proves the applied pose/K reach the image consumer."""
    from embodichain.lab.sim.cfg import DenoisingCfg, VisualObjectCfg
    from embodichain.lab.sim.shapes import CubeCfg

    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            device="cuda:0",
            render_cfg=RenderCfg(
                renderer="hybrid",
                denoising=DenoisingCfg(window="optix", offscreen="optix"),
            ),
        )
    )
    try:
        sim.add_visual_object(
            VisualObjectCfg(
                uid="depth_target", shape=CubeCfg(size=(2, 2, 0.2)), init_pos=(0, 0, 1)
            )
        )
        cfg_type = StereoCameraCfg if stereo else CameraCfg
        cfg = cfg_type(
            uid="depth_camera",
            width=32,
            height=32,
            intrinsics=(40, 42, 16, 16),
            enable_depth=True,
        )
        if stereo:
            cfg.intrinsics_right = cfg.intrinsics

        def check_next_frame(camera: Camera, expected: float) -> None:
            camera.update()
            for key in (("depth", "depth_right") if stereo else ("depth",)):
                assert camera.get_data()[key][0, 16, 16].item() == pytest.approx(
                    expected, abs=2e-3
                )

        camera = sim.add_sensor(cfg)
        sim.prepare()
        pose = torch.eye(4, device=sim.device).unsqueeze(0)
        pose[:, 2, 3] = 3
        camera.set_local_pose(pose)
        # Camera z=3 minus top surface z=1.1 gives 1.9 metres.
        check_next_frame(camera, 1.9)
        pose[:, 2, 3] = 4
        camera.set_local_pose(pose)
        check_next_frame(camera, 2.9)
        sim.add_visual_object(
            VisualObjectCfg(
                uid="distant_target",
                shape=CubeCfg(size=(0.1, 0.1, 0.1)),
                init_pos=(10, 10, -1),
            )
        )
        sim.prepare()
        camera.set_intrinsics(torch.tensor(cfg.intrinsics, device=sim.device))
        check_next_frame(camera, 2.9)
        sim.remove_asset(camera.uid)
        with pytest.raises(RuntimeError, match="destroyed"):
            camera.set_intrinsics(torch.tensor(cfg.intrinsics))
        # Reusing the shared target name must not revive the old facade.
        camera = sim.add_sensor(cfg)
        camera.set_local_pose(pose)
        check_next_frame(camera, 2.9)
    finally:
        sim.close()


@pytest.mark.no_sim
@pytest.mark.parametrize("stereo", [False, True])
@pytest.mark.parametrize("include_overlays", [False, True])
def test_ground_visibility_preflight_and_selected_reset(
    stereo, include_overlays
) -> None:
    """Invalid batches cannot partially change camera policy or enqueue writes."""
    camera = object.__new__(StereoCamera if stereo else Camera)
    owner = MagicMock()
    owner._GROUND_RENDER_CATEGORY = 1
    camera._owner_ref = lambda: owner
    camera._is_destroyed = False
    camera.num_instances = 4
    views = [[MagicMock() for _ in range(2 if stereo else 1)] for _ in range(4)]
    camera._entities = [
        PairCameraView(*pair, np.eye(4)) if stereo else pair[0] for pair in views
    ]
    camera._ground_plane_visibility = [True] * 4
    camera._capture_metadata = None
    camera.cfg = CameraCfg(include_visual_overlays=include_overlays)
    camera._reset_pose = MagicMock()
    for ids in ([0, 4], [0, 0], [1.5]):
        with pytest.raises(ValueError):
            camera.set_ground_plane_visibility(False, ids)
    for pair in views:
        for view in pair:
            view.set_excluded_render_categories.assert_not_called()
    camera.set_ground_plane_visibility(False, torch.tensor([1, 3]))
    assert camera._ground_plane_visibility == [True, False, True, False]
    camera.reset([1])
    assert camera._ground_plane_visibility == [True, True, True, False]
    # Ground uses bit 0; default sensor images must also exclude marker bit 31.
    marker_mask = 0 if include_overlays else 1 << 31
    for view in views[1]:
        assert view.set_excluded_render_categories.call_args.args == (marker_mask,)
    for view in views[3]:
        assert view.set_excluded_render_categories.call_args.args == (1 | marker_mask,)
    for index in (0, 2):
        for view in views[index]:
            view.set_excluded_render_categories.assert_not_called()
    camera._is_destroyed = True
    with pytest.raises(RuntimeError, match="destroyed"):
        camera.set_ground_plane_visibility(True)


@pytest.mark.no_sim
def test_ground_visibility_missing_sdk_fails_before_allocating_camera(
    monkeypatch,
) -> None:
    owner = MagicMock(num_envs=4)
    owner._require_ground_plane_filtering.side_effect = RuntimeError("SDK capability")
    with pytest.raises(RuntimeError, match="SDK capability"):
        Camera(CameraCfg(ground_plane_visible=False), owner=owner)
    owner.get_world.assert_not_called()


@pytest.mark.gpu
@pytest.mark.subprocess_sim
@pytest.mark.parametrize("renderer", ["fast-rt", "hybrid"])
def test_parallel_camera_ground_visibility_rgb_depth_reset_and_rebuild(
    renderer: str,
) -> None:
    """Qualify each native renderer in its own process, independent of DLSS."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys; "
            "runpy.run_path(sys.argv[1])['_run_camera_ground_visibility_case'](sys.argv[2])",
            str(Path(__file__).resolve()),
            renderer,
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _run_camera_ground_visibility_case(renderer: str) -> None:
    """Mixed policies within a group and between cameras preserve one physical floor."""
    from dexsim.types import Renderer
    from embodichain.lab.sim.cfg import VisualObjectCfg
    from embodichain.lab.sim.shapes import CubeCfg

    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            device="cpu",
            num_envs=4,
            # Ground filtering compares raw RGB/depth; NGX availability and
            # reconstruction at this tiny resolution are separate contracts.
            render_cfg=RenderCfg(
                renderer=renderer,
                denoising=DenoisingCfg(window="off", offscreen="off"),
            ),
        )
    )
    try:
        assert (
            sim.get_world().get_renderer_type()
            == {
                "fast-rt": Renderer.FASTRT,
                "hybrid": Renderer.HYBRID,
            }[renderer]
        )
        sim.add_visual_object(
            VisualObjectCfg(
                uid="under_floor",
                shape=CubeCfg(size=(1, 1, 1)),
                init_pos=(0, 0, -2),
            )
        )
        cameras = [
            sim.add_sensor(
                CameraCfg(
                    uid=name,
                    width=32,
                    height=32,
                    intrinsics=(28, 28, 16, 16),
                    enable_depth=True,
                    ground_plane_visible=visible,
                    extrinsics=CameraCfg.ExtrinsicsCfg(
                        eye=(0, 0, 3),
                        target=(0, 0, 0),
                        up=(0, 1, 0),
                    ),
                )
            )
            for name, visible in (("training", False), ("debug", True))
        ]
        sim.prepare()
        sim.enable_physics(False)

        def capture():
            sim.render_camera_group([camera.group_id for camera in cameras])
            for camera in cameras:
                camera.update(fetch_only=True)
            return [camera.get_data()["depth"][:, 16, 16].clone() for camera in cameras]

        hidden, shown = capture()
        torch.testing.assert_close(hidden, torch.full((4,), 4.5), atol=0.04, rtol=0)
        torch.testing.assert_close(shown, torch.full((4,), 3.0), atol=0.04, rtol=0)
        rgb_hidden = cameras[0].get_data()["color"].clone().float()
        rgb_shown = cameras[1].get_data()["color"].clone().float()
        assert (rgb_hidden[..., :3] - rgb_shown[..., :3]).abs().mean() > 1.0
        floor_desc = sim._default_plane.object_desc
        assert floor_desc.physics is not None and floor_desc.collisions

        cameras[0].set_ground_plane_visibility(True, [1, 3])
        mixed, _ = capture()
        torch.testing.assert_close(
            mixed, torch.tensor([4.5, 3.0, 4.5, 3.0]), atol=0.04, rtol=0
        )
        metadata = cameras[0].get_capture_metadata()
        assert metadata["ground_plane_visible"] == (False, True, False, True)
        cameras[0].reset([1])
        reset, _ = capture()
        torch.testing.assert_close(
            reset, torch.tensor([4.5, 4.5, 4.5, 3.0]), atol=0.04, rtol=0
        )
        assert metadata["ground_plane_visible"] == (False, True, False, True)

        sim.add_visual_object(
            VisualObjectCfg(
                uid="rebuild_trigger",
                shape=CubeCfg(),
                init_pos=(5, 0, 2),
            )
        )
        sim.prepare()
        rebuilt, _ = capture()
        torch.testing.assert_close(rebuilt, reset, atol=0.04, rtol=0)
        sim.set_ground_plane_visibility(False)
        globally_hidden = capture()
        for depth in globally_hidden:
            torch.testing.assert_close(depth, torch.full((4,), 4.5), atol=0.04, rtol=0)
        assert cameras[1].get_capture_metadata()["ground_plane_visible"] == (False,) * 4
        assert sim._default_plane.object_desc.physics is not None
    finally:
        sim.close()


@pytest.mark.no_sim
def test_stereo_ground_exclusion_updates_both_eyes() -> None:
    left, right = MagicMock(), MagicMock()
    pair = PairCameraView(left, right, np.eye(4, dtype=np.float32))
    pair.set_excluded_render_categories(1)
    left.set_excluded_render_categories.assert_called_once_with(1)
    right.set_excluded_render_categories.assert_called_once_with(1)


@pytest.mark.no_sim
def test_failed_image_read_invalidates_capture_metadata() -> None:
    camera = object.__new__(Camera)
    camera.cfg = CameraCfg()
    camera._capture_metadata = {"capture_sequence": 1}
    camera._pending_capture_metadata = {"capture_sequence": 2}
    camera._owner_ref = lambda: None
    camera._frame_buffer = MagicMock()
    camera._frame_buffer.get_rgb_gpu_buffer.side_effect = RuntimeError("read failed")
    camera._camera_lease = _CameraGroupLease(
        0,
        "failed",
        (_CameraGroupSlice(SimpleNamespace(native=camera._frame_buffer), 0, 1),),
    )
    with pytest.raises(RuntimeError, match="read failed"):
        camera.update(fetch_only=True)
    assert camera.get_capture_metadata() is None


@pytest.mark.no_sim
def test_independent_stereo_pipeline_switch_invalidates_only_its_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import dexsim
    from embodichain.lab.sim.sensors._camera_group_pool import _CameraGroupPool

    monkeypatch.setattr(
        dexsim,
        "get_world_config",
        lambda: SimpleNamespace(renderer=dexsim.types.Renderer.UNIFIED),
    )
    owner = object.__new__(SimulationManager)
    camera = object.__new__(StereoCamera)
    camera._is_destroyed = False
    camera._owner_ref = lambda: owner
    camera.cfg = StereoCameraCfg(uid="preview", independent_selection=True)
    groups = (MagicMock(), MagicMock())
    for gid, group in enumerate(groups):
        group.get_group_id.return_value = gid
        group.set_render_pipeline.return_value = True
    scene = MagicMock()
    scene.create_camera_group.side_effect = groups
    camera._camera_groups = _CameraGroupPool(1).acquire(camera.cfg, 2, scene).groups
    other = MagicMock(spec=Camera)
    other.group_ids = (2,)
    other._capture_metadata = {"valid": True}
    owner._sensors = {"preview": camera, "other": other}
    owner._gaussian_captures = {gid: {} for gid in (0, 1, 2)}

    camera._capture_metadata = {"valid": True}
    owner._invalidate_gaussian_captures(1)
    assert camera.get_capture_metadata() is None
    assert set(owner._gaussian_captures) == {0, 2}
    assert camera.set_render_pipeline("rt")
    assert set(owner._gaussian_captures) == {2}
    assert other._capture_metadata == {"valid": True}
    for group in groups:
        group.set_render_pipeline.assert_called_once()


@pytest.mark.no_sim
def test_stereo_selection_is_scoped_to_the_selected_eye_and_arena():
    camera = object.__new__(StereoCamera)
    camera._is_destroyed = False
    camera._camera_handles = tuple(MagicMock() for _ in range(4))
    camera._num_instances = 2
    camera.cfg = StereoCameraCfg(uid="preview", independent_selection=True)
    groups = [MagicMock() for _ in range(4)]
    for group in groups:
        group.get_render_pipeline_state.return_value = {"styled_selection": True}
    camera._camera_lease = _CameraGroupLease(
        0, "preview", tuple(_CameraGroupSlice(group, 0, 1) for group in groups)
    )
    camera.set_overlay_selection([(42, -1)], env_ids=[1], eye="right")
    assert [h.set_overlay_selection.call_count for h in groups] == [
        0,
        0,
        0,
        1,
    ]
    camera.set_overlay_selection([], env_ids=[0])
    assert [h.set_overlay_selection.call_count for h in groups] == [
        1,
        0,
        1,
        1,
    ]
    with pytest.raises(ValueError, match="four"):
        camera.set_overlay_selection([(42, -1)], outline_width=3.0)
    camera._camera_lease = _CameraGroupLease(
        0, "preview", (_CameraGroupSlice(groups[0], 0, 4),), owns_targets=False
    )
    with pytest.raises(ValueError, match="independent_selection"):
        camera.set_overlay_selection([(42, -1)])
    assert groups[0].set_overlay_selection.call_count == 1


@pytest.mark.no_sim
def test_camera_reset_history_routes_views_deduplicates_groups_and_guards_sdk():
    """reset_history routes env_ids/eye, deduplicates shared groups, and checks SDK."""
    camera = object.__new__(StereoCamera)
    camera._is_destroyed = False
    handles = tuple(MagicMock() for _ in range(4))
    camera._camera_handles = handles
    camera._num_instances = 2
    camera._capture_metadata = {"valid": True}
    camera.cfg = StereoCameraCfg(uid="preview", independent_selection=True)
    groups = [MagicMock() for _ in range(4)]
    camera._camera_lease = _CameraGroupLease(
        0, "preview", tuple(_CameraGroupSlice(group, 0, 1) for group in groups)
    )

    camera.reset_history(env_ids=[1], eye="right")
    assert [h.reset_history.call_count for h in handles] == [0, 0, 0, 1]
    assert camera._capture_metadata is None

    camera.reset_history(env_ids=[0])
    assert [h.reset_history.call_count for h in handles] == [1, 0, 1, 1]

    # Empty env_ids is a no-op.
    camera.reset_history(env_ids=[])
    assert [h.reset_history.call_count for h in handles] == [1, 0, 1, 1]

    # Shared camera group deduplicates redundant native reset calls.
    camera._camera_lease = _CameraGroupLease(
        0, "preview", (_CameraGroupSlice(groups[0], 0, 4),), owns_targets=False
    )
    camera.reset_history()
    assert [h.reset_history.call_count for h in handles] == [2, 0, 1, 1]

    # Older SDKs without reset_history raise NotImplementedError.
    camera._camera_handles = (SimpleNamespace(),)
    camera._num_instances = 1
    camera._camera_lease = None
    with pytest.raises(NotImplementedError, match="DexSim 0.7.1"):
        camera.reset_history(eye="left")

    # Destroyed cameras reject reset_history.
    camera._is_destroyed = True
    with pytest.raises(RuntimeError, match="destroyed"):
        camera.reset_history()


@pytest.mark.gpu
@pytest.mark.subprocess_sim
def test_offlinert_agx_temporal_mode_and_camera_reset_history():
    """Verify AgX tone mapping, OptiX temporal surface mode, and reset_history on GPU."""
    import dexsim

    if (
        getattr(dexsim.types.ToneMappingType, "AGX", None) is None
        or getattr(dexsim.types, "OptixTemporalMode", None) is None
    ):
        pytest.skip("DexSim 0.7.1+ with AgX and OptixTemporalMode is required.")

    script = """
import torch
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    DenoisingCfg,
    RenderCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
)
from embodichain.lab.sim.sensors import CameraCfg
from embodichain.lab.sim.shapes import CubeCfg

with SimulationManager(
    SimulationManagerCfg(
        headless=True,
        num_envs=1,
        device="cuda:0",
        startup_summary="off",
        render_cfg=RenderCfg(
            renderer="rt",
            spp=1,
            denoising=DenoisingCfg(window="off", offscreen="optix"),
            optix_temporal_mode="surface",
            tone_mapping_enabled=True,
            tone_mapping_type="agx-medium-high-contrast",
        ),
    )
) as sim:
    sim.add_rigid_object(
        RigidObjectCfg(
            uid="cube",
            shape=CubeCfg(size=[0.2, 0.2, 0.2]),
            attrs=RigidBodyPhysicsCfg(),
            body_type="static",
            init_pos=(0.0, 0.0, 0.1),
        )
    )
    cam = sim.add_sensor(
        CameraCfg(
            uid="cam",
            width=64,
            height=64,
            independent_selection=True,
            extrinsics=CameraCfg.ExtrinsicsCfg(eye=(0.8, 0.0, 0.4), target=(0.0, 0.0, 0.1)),
        )
    )
    sim.prepare()
    cam.update()
    first = cam.get_data()["color"].clone()
    assert first.shape == (1, 64, 64, 4) and first.dtype == torch.uint8
    cam.look_at(
        torch.tensor([[0.0, 0.8, 0.4]], device=cam.device),
        torch.tensor([[0.0, 0.0, 0.1]], device=cam.device),
    )
    cam.reset_history()
    cam.update()
    second = cam.get_data()["color"]
    assert second.shape == (1, 64, 64, 4) and second.dtype == torch.uint8
print("OFFLINERT_AGX_TEMPORAL_OK")
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        timeout=180,
    )
    assert result.returncode == 0 and "OFFLINERT_AGX_TEMPORAL_OK" in result.stdout, (
        result.stdout + result.stderr
    )
