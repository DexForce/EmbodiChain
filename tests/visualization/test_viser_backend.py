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

from types import SimpleNamespace
from dataclasses import replace

import numpy as np
import pytest

from embodichain.lab.visualization import (
    CameraImage,
    CameraImageFrame,
    CameraSpec,
    DynamicMeshUpdate,
    FrameOverlay,
    GizmoSpec,
    GizmoState,
    JointControlSpec,
    JointControlState,
    MeshMarkerOverlay,
    MeshGeometry,
    PointCloudOverlay,
    SceneFrame,
    SceneManifest,
    SceneNode,
    SceneOverlays,
    ViserServerCfg,
)
from embodichain.lab.visualization.backends.viser import ViserBackend

REPLAY_INITIAL_STEP = 2
REPLAY_TARGET_STEP = 7
REPLAY_MAX_STEP = 9


class _Handle(SimpleNamespace):
    def remove(self) -> None:
        self.removed = True
        if hasattr(self, "visible"):
            self.visible = False


class _TransformControls(_Handle):
    def on_update(self, callback: object) -> object:
        self.update_callback = callback
        return callback

    def on_drag_start(self, callback: object) -> object:
        self.drag_start_callback = callback
        return callback

    def on_drag_end(self, callback: object) -> object:
        self.drag_end_callback = callback
        return callback


class _Folder(_Handle):
    def __enter__(self) -> _Folder:
        self.gui._folder_stack.append(self.label)
        return self

    def __exit__(self, *args: object) -> None:
        assert self.gui._folder_stack.pop() == self.label


class _Checkbox:
    def __init__(self, initial_value: bool) -> None:
        self.value = initial_value

    def on_update(self, callback: object) -> object:
        self.callback = callback
        return callback


class _Dropdown:
    def __init__(self, options: list[str], initial_value: str) -> None:
        self.options = options
        self.value = initial_value

    def on_update(self, callback: object) -> object:
        self.callback = callback
        return callback


class _ValueControl(_Handle):
    def on_update(self, callback: object) -> object:
        self.callback = callback
        return callback


class _Button(_Handle):
    def on_click(self, callback: object) -> object:
        self.callback = callback
        return callback


class _Gui:
    def __init__(self) -> None:
        self.checkboxes: dict[str, _Checkbox] = {}
        self.dropdowns: dict[str, _Dropdown] = {}
        self.sliders: dict[str, _ValueControl] = {}
        self.numbers: dict[str, _ValueControl] = {}
        self.buttons: dict[str, _Button] = {}
        self.folders: dict[str, _Folder] = {}
        self.image_handles: list[_Handle] = []
        self._folder_stack: list[str] = []

    def reset(self) -> None:
        self.checkboxes.clear()
        self.dropdowns.clear()
        self.sliders.clear()
        self.numbers.clear()
        self.buttons.clear()
        self.folders.clear()
        self.image_handles.clear()
        self._folder_stack.clear()

    def add_markdown(self, content: str) -> _Handle:
        return _Handle(content=content)

    def add_folder(self, label: str, **kwargs: object) -> _Folder:
        folder = _Folder(
            gui=self,
            label=label,
            parent_folder=self._folder_stack[-1] if self._folder_stack else None,
            removed=False,
            **kwargs,
        )
        self.folders[label] = folder
        return folder

    def add_checkbox(self, label: str, initial_value: bool) -> _Checkbox:
        checkbox = _Checkbox(initial_value)
        self.checkboxes[label] = checkbox
        return checkbox

    def add_dropdown(
        self,
        label: str,
        options: list[str],
        initial_value: str,
    ) -> _Dropdown:
        dropdown = _Dropdown(options, initial_value)
        self.dropdowns[label] = dropdown
        return dropdown

    def add_slider(
        self,
        label: str,
        *,
        min: float,
        max: float,
        step: float,
        initial_value: float,
        marks: tuple[object, ...],
        disabled: bool,
        hint: str,
    ) -> _ValueControl:
        slider = _ValueControl(
            value=initial_value,
            min=min,
            max=max,
            step=step,
            marks=marks,
            disabled=disabled,
            hint=hint,
        )
        self.sliders[label] = slider
        return slider

    def add_number(
        self,
        label: str,
        *,
        initial_value: float,
        min: float | None,
        max: float | None,
        step: float,
        disabled: bool,
        hint: str,
    ) -> _ValueControl:
        number = _ValueControl(
            value=initial_value,
            min=min,
            max=max,
            step=step,
            disabled=disabled,
            hint=hint,
        )
        self.numbers[label] = number
        return number

    def add_button(self, label: str, **options: object) -> _Button:
        button = _Button(label=label)
        self.buttons[label] = button
        return button

    def add_image(self, image: np.ndarray, **kwargs: object) -> _Handle:
        kwargs.setdefault("visible", True)
        kwargs.setdefault(
            "parent_folder",
            self._folder_stack[-1] if self._folder_stack else None,
        )
        handle = _Handle(image=image, removed=False, **kwargs)
        self.image_handles.append(handle)
        return handle


class _Scene:
    def __init__(self) -> None:
        self.mesh_uploads = 0
        self.dynamic_mesh_uploads = 0
        self.mesh_handles: list[_Handle] = []
        self.dynamic_mesh_handles: list[_Handle] = []
        self.camera_handles: list[_Handle] = []
        self.frame_handles: list[_Handle] = []
        self.point_cloud_handles: list[_Handle] = []
        self.grid_handles: list[_Handle] = []
        self.transform_controls: list[_TransformControls] = []
        self.pointer_callbacks: list[tuple[str, object]] = []

    def reset(self) -> None:
        pass

    def set_up_direction(self, direction: str) -> None:
        self.up_direction = direction

    def add_frame(self, name: str, **kwargs: object) -> _Handle:
        kwargs.setdefault("visible", True)
        handle = _Handle(name=name, removed=False, **kwargs)
        self.frame_handles.append(handle)
        return handle

    def add_batched_meshes_simple(self, name: str, **kwargs: object) -> _Handle:
        self.mesh_uploads += 1
        handle = _Handle(name=name, visible=True, **kwargs)
        self.mesh_handles.append(handle)
        return handle

    def add_mesh_simple(self, name: str, **kwargs: object) -> _Handle:
        self.dynamic_mesh_uploads += 1
        kwargs.setdefault("visible", True)
        handle = _Handle(name=name, removed=False, **kwargs)
        self.dynamic_mesh_handles.append(handle)
        return handle

    def add_glb(self, name: str, glb_data: bytes, **kwargs: object) -> _Handle:
        handle = _Handle(
            name=name, glb_data=glb_data, removed=False, visible=True, **kwargs
        )
        self.dynamic_mesh_handles.append(handle)
        return handle

    def add_camera_frustum(self, name: str, **kwargs: object) -> _Handle:
        handle = _Handle(name=name, removed=False, **kwargs)
        self.camera_handles.append(handle)
        return handle

    def add_grid(self, name: str, **kwargs: object) -> _Handle:
        handle = _Handle(name=name, removed=False, **kwargs)
        self.grid_handles.append(handle)
        return handle

    def add_point_cloud(self, name: str, **kwargs: object) -> _Handle:
        handle = _Handle(name=name, visible=True, removed=False, **kwargs)
        self.point_cloud_handles.append(handle)
        return handle

    def add_transform_controls(
        self,
        name: str,
        **kwargs: object,
    ) -> _TransformControls:
        kwargs.setdefault(
            "position",
            np.zeros((3,), dtype=np.float32),
        )
        kwargs.setdefault(
            "wxyz",
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        )
        handle = _TransformControls(name=name, removed=False, **kwargs)
        self.transform_controls.append(handle)
        return handle

    def on_pointer_event(self, event_type: str):
        """Register a pointer callback like viser's scene API (test-only)."""

        def decorator(callback: object) -> object:
            self.pointer_callbacks[:] = [(event_type, callback)]
            return callback

        return decorator

    def remove_pointer_callback(self) -> None:
        self.pointer_callbacks.clear()


class _Server:
    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs
        self.scene = _Scene()
        self.gui = _Gui()
        self.stopped = False
        self.disconnect_callback: object | None = None

    def get_port(self) -> int:
        return 8765

    def get_clients(self) -> dict[str, object]:
        return {}

    def flush(self) -> None:
        pass

    def on_client_disconnect(self, callback: object) -> object:
        self.disconnect_callback = callback
        return callback

    def stop(self) -> None:
        self.stopped = True


def test_viser_backend_adds_one_meter_default_ground_grid() -> None:
    server = _Server()
    backend = ViserBackend(ViserServerCfg(port=8765), server_factory=lambda **_: server)

    backend.start()
    backend.publish_manifest(SceneManifest("run", 1, (), ()))
    backend.publish_manifest(SceneManifest("run", 2, (), ()))

    assert len(server.scene.grid_handles) == 1
    grid = server.scene.grid_handles[0]
    assert grid.name == "/world/default_ground"
    assert grid.plane == "xy"
    assert grid.width == 1000.0
    assert grid.height == 1000.0
    assert grid.cell_size == 1.0
    assert grid.section_size == 10.0

    backend.stop()


def test_viser_backend_renders_axis_marker_frame_overlay() -> None:
    server = _Server()
    backend = ViserBackend(ViserServerCfg(port=8765), server_factory=lambda **_: server)
    marker = FrameOverlay(
        overlay_id="marker:place_target_axis:0",
        position=np.array([-0.4, 0.48, 0.1], dtype=np.float32),
        wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        axes_length=0.2,
        axes_radius=0.01,
    )
    frame = SceneFrame(
        run_id="run",
        scene_revision=1,
        sequence=1,
        sim_step=1,
        sim_time=0.01,
        node_ids=(),
        positions=np.empty((0, 3), dtype=np.float32),
        wxyz=np.empty((0, 4), dtype=np.float32),
        visible=np.empty((0,), dtype=np.bool_),
        overlays=SceneOverlays(frames=(marker,)),
    )

    backend.start()
    backend.publish_manifest(SceneManifest("run", 1, (), ()))
    assert backend.publish_frame(frame)

    handle = next(
        handle
        for handle in server.scene.frame_handles
        if handle.name.startswith("/overlays/frames/")
    )
    assert handle.name == "/overlays/frames/marker%3Aplace_target_axis%3A0"
    assert handle.axes_length == 0.2
    assert handle.axes_radius == 0.01
    np.testing.assert_allclose(handle.position, marker.position)
    np.testing.assert_allclose(handle.wxyz, marker.wxyz)
    assert handle.visible
    backend.stop()


def _mesh_marker(
    *,
    position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    color: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 1.0),
    env_id: int | None = 0,
) -> MeshMarkerOverlay:
    return MeshMarkerOverlay(
        overlay_id="goal",
        vertices=np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            dtype=np.float32,
        ),
        faces=np.array([[0, 1, 2]], dtype=np.uint32),
        position=np.asarray(position, dtype=np.float32),
        wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        scale=np.asarray(scale, dtype=np.float32),
        color=color,
        env_id=env_id,
    )


def _empty_frame_with_mesh(
    overlay: MeshMarkerOverlay | None, sequence: int
) -> SceneFrame:
    return SceneFrame(
        run_id="run",
        scene_revision=1,
        sequence=sequence,
        sim_step=sequence,
        sim_time=sequence * 0.01,
        node_ids=(),
        positions=np.empty((0, 3), dtype=np.float32),
        wxyz=np.empty((0, 4), dtype=np.float32),
        visible=np.empty((0,), dtype=np.bool_),
        overlays=SceneOverlays(meshes=() if overlay is None else (overlay,)),
    )


def test_viser_backend_reuses_mesh_marker_handles_until_geometry_changes() -> None:
    server = _Server()
    backend = ViserBackend(ViserServerCfg(port=8765), server_factory=lambda **_: server)
    initial = _mesh_marker(color=(1.0, 0.0, 0.0, 0.4))

    backend.start()
    backend.publish_manifest(SceneManifest("run", 1, (), ()))
    assert backend.publish_frame(_empty_frame_with_mesh(initial, 1))
    handle = server.scene.dynamic_mesh_handles[-1]
    np.testing.assert_allclose(handle.vertices, initial.vertices)
    assert handle.color == (255, 0, 0)
    assert handle.opacity == 0.4
    assert handle.side == "double"
    assert handle.cast_shadow is False
    assert handle.receive_shadow is False

    styled = _mesh_marker(position=(1.0, 2.0, 3.0), color=(0.0, 1.0, 0.0, 0.7))
    assert backend.publish_frame(_empty_frame_with_mesh(styled, 2))
    assert server.scene.dynamic_mesh_handles[-1] is handle
    np.testing.assert_allclose(handle.position, [1.0, 2.0, 3.0])
    assert handle.color == (0, 255, 0)
    assert handle.opacity == 0.7

    scaled = _mesh_marker(scale=(2.0, 3.0, 4.0))
    assert backend.publish_frame(_empty_frame_with_mesh(scaled, 3))
    replacement = server.scene.dynamic_mesh_handles[-1]
    assert replacement is not handle
    assert handle.removed
    np.testing.assert_allclose(
        replacement.vertices,
        scaled.vertices * np.array([2.0, 3.0, 4.0], dtype=np.float32),
    )

    assert backend.publish_frame(_empty_frame_with_mesh(None, 4))
    assert replacement.removed
    backend.stop()


def test_viser_textured_markers_export_unlit_glb_and_preserve_pose_updates() -> None:
    import io
    import json
    import struct
    import trimesh

    server = _Server()
    backend = ViserBackend(ViserServerCfg(port=8765), server_factory=lambda **_: server)
    texture = np.full((2, 2, 4), [255, 128, 0, 255], dtype=np.uint8)
    marker = replace(
        _mesh_marker(color=(0.5, 0.5, 0.5, 0.4)),
        texture=texture,
        uv_coords=np.array([[0, 0], [1, 0], [0, 1]]),
        texture_wrap=("mirror", "clamp"),
    )
    backend.start()
    backend.publish_manifest(SceneManifest("run", 1, (), ()))
    backend.publish_frame(_empty_frame_with_mesh(marker, 1))
    handle = server.scene.dynamic_mesh_handles[-1]
    json_size = struct.unpack_from("<I", handle.glb_data, 12)[0]
    tree = json.loads(handle.glb_data[20 : 20 + json_size])
    material = tree["materials"][0]
    assert "KHR_materials_unlit" in material["extensions"]
    assert material["alphaMode"] == "BLEND"
    assert tree["samplers"] == [{"wrapS": 33648, "wrapT": 33071}]
    np.testing.assert_allclose(
        material["pbrMetallicRoughness"]["baseColorFactor"],
        [0.21404114] * 3 + [0.4],
        atol=1 / 255,
    )
    loaded = trimesh.load_scene(io.BytesIO(handle.glb_data), file_type="glb")
    geometry = next(iter(loaded.geometry.values()))
    np.testing.assert_array_equal(
        np.asarray(geometry.visual.material.baseColorTexture), texture
    )
    np.testing.assert_allclose(geometry.visual.uv, marker.uv_coords)
    moved = replace(marker, position=np.array([1, 2, 3]))
    backend.publish_frame(_empty_frame_with_mesh(moved, 2))
    assert server.scene.dynamic_mesh_handles[-1] is handle
    np.testing.assert_array_equal(handle.position, [1, 2, 3])
    faded = replace(moved, color=(0.5, 0.5, 0.5, 0.1))
    backend.publish_frame(_empty_frame_with_mesh(faded, 3))
    assert handle.removed
    replacement = server.scene.dynamic_mesh_handles[-1]
    np.testing.assert_array_equal(replacement.position, [1, 2, 3])
    backend.publish_frame(_empty_frame_with_mesh(replace(faded, unlit=False), 4))
    assert replacement.removed
    lit = server.scene.dynamic_mesh_handles[-1]
    json_size = struct.unpack_from("<I", lit.glb_data, 12)[0]
    lit_tree = json.loads(lit.glb_data[20 : 20 + json_size])
    assert "KHR_materials_unlit" not in lit_tree.get("extensionsUsed", [])
    assert "KHR_materials_unlit" not in lit_tree["materials"][0].get("extensions", {})
    backend.publish_frame(_empty_frame_with_mesh(None, 5))
    assert lit.removed
    backend.stop()


def test_viser_backend_mesh_marker_respects_environment_and_category_visibility() -> (
    None
):
    server = _Server()
    backend = ViserBackend(ViserServerCfg(port=8765), server_factory=lambda **_: server)
    geometry = MeshGeometry(
        "env-geometry",
        np.empty((0, 3), dtype=np.float32),
        np.empty((0, 3), dtype=np.uint32),
    )
    node = SceneNode(
        node_id="env:0/rigid:empty",
        path="/envs/0/rigid_objects/empty",
        parent_id="env:0",
        env_id=0,
        kind="rigid_object",
        geometry_id=geometry.geometry_id,
    )
    frame = replace(
        _empty_frame_with_mesh(_mesh_marker(), 1),
        node_ids=(node.node_id,),
        positions=np.zeros((1, 3), dtype=np.float32),
        wxyz=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        visible=np.ones((1,), dtype=np.bool_),
    )

    backend.start()
    backend.publish_manifest(SceneManifest("run", 1, (node,), (geometry,)))
    assert backend.publish_frame(frame)
    handle = server.scene.dynamic_mesh_handles[-1]
    assert handle.visible

    server.gui.checkboxes["Environment 0"].callback(
        SimpleNamespace(target=SimpleNamespace(value=False))
    )
    backend.poll()
    assert not handle.visible
    server.gui.checkboxes["Markers"].callback(
        SimpleNamespace(target=SimpleNamespace(value=False))
    )
    backend.poll()
    server.gui.checkboxes["Environment 0"].callback(
        SimpleNamespace(target=SimpleNamespace(value=True))
    )
    backend.poll()
    assert not handle.visible
    backend.stop()


def test_viser_backend_point_clouds_follow_arena_visibility() -> None:
    server = _Server()
    backend = ViserBackend(ViserServerCfg(port=8765), server_factory=lambda **_: server)
    points = np.zeros((1, 3), dtype=np.float32)
    clouds = (
        PointCloudOverlay("arena-1", points, env_id=1),
        PointCloudOverlay("arena-2", points, env_id=2),
        PointCloudOverlay("global", points),
    )
    frame = replace(
        _empty_frame_with_mesh(None, 1), overlays=SceneOverlays(point_clouds=clouds)
    )
    backend.start()
    try:
        backend.publish_manifest(SceneManifest("run", 1, (), ()))
        assert backend.publish_frame(frame)
        handles = server.scene.point_cloud_handles
        assert [handle.visible for handle in handles] == [True, True, True]

        server.gui.checkboxes["Environment 1"].callback(
            SimpleNamespace(target=SimpleNamespace(value=False))
        )
        backend.poll()
        assert [handle.visible for handle in handles] == [False, True, True]
        assert backend.publish_frame(replace(frame, sequence=2))
        assert [handle.visible for handle in handles] == [False, True, True]
    finally:
        backend.stop()


def test_viser_backend_uploads_static_mesh_once_and_updates_only_poses() -> None:
    server = _Server()
    backend = ViserBackend(ViserServerCfg(port=8765), server_factory=lambda **_: server)
    geometry = MeshGeometry(
        geometry_id="sha256:mesh",
        vertices=np.array(
            [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]],
            dtype=np.float32,
        ),
        faces=np.array([[0, 1, 2]], dtype=np.uint32),
    )
    nodes = tuple(
        SceneNode(
            node_id=f"env:{env_id}/rigid:cube",
            path=f"/envs/{env_id}/rigid_objects/cube",
            parent_id=f"env:{env_id}",
            env_id=env_id,
            kind="rigid_object",
            geometry_id=geometry.geometry_id,
        )
        for env_id in range(2)
    )
    cameras = tuple(
        CameraSpec(
            camera_id=f"env:{env_id}/camera:camera",
            sensor_uid="camera",
            env_id=env_id,
            path=f"/envs/{env_id}/cameras/camera",
            fov_y=0.8,
            aspect=4.0 / 3.0,
            near=0.01,
            far=10.0,
        )
        for env_id in range(2)
    )
    manifest = SceneManifest("run", 1, nodes, (geometry,), cameras)
    frame = SceneFrame(
        run_id="run",
        scene_revision=1,
        sequence=1,
        sim_step=1,
        sim_time=0.01,
        node_ids=tuple(node.node_id for node in nodes),
        positions=np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float32),
        wxyz=np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        visible=np.ones((2,), dtype=np.bool_),
        camera_ids=tuple(camera.camera_id for camera in cameras),
        camera_positions=np.array([[0.0, 0.0, 1.0], [2.0, 0.0, 1.0]], dtype=np.float32),
        camera_wxyz=np.array(
            [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
            dtype=np.float32,
        ),
    )

    backend.start()
    backend.publish_manifest(manifest)
    assert backend.publish_frame(frame)
    assert backend.publish_frame(frame)
    original_handle = server.scene.mesh_handles[0]
    assert server.scene.camera_handles[0].visible
    assert not server.scene.camera_handles[1].visible
    image_frame = CameraImageFrame(
        run_id="run",
        scene_revision=1,
        sequence=1,
        sim_step=1,
        sim_time=0.01,
        images=tuple(
            CameraImage(
                camera_id=camera.camera_id,
                image=np.full((2, 3, 3), env_id + 1, dtype=np.uint8),
            )
            for env_id, camera in enumerate(cameras)
        ),
    )
    assert backend.publish_camera_images(image_frame)
    visible_images = [
        handle
        for handle in server.gui.image_handles
        if not handle.removed and handle.visible
    ]
    assert len(visible_images) == 1
    assert np.all(visible_images[0].image == 1)
    camera_environment = server.gui.dropdowns["Environment"]
    camera_environment.callback(SimpleNamespace(target=SimpleNamespace(value="1")))
    backend.poll()
    assert not server.scene.camera_handles[0].visible
    assert server.scene.camera_handles[1].visible
    visible_images = [
        handle
        for handle in server.gui.image_handles
        if not handle.removed and handle.visible
    ]
    assert len(visible_images) == 1
    assert np.all(visible_images[0].image == 2)

    environment_one = server.gui.checkboxes["Environment 1"]
    environment_one.callback(SimpleNamespace(target=SimpleNamespace(value=False)))
    backend.poll()
    assert not server.scene.camera_handles[1].visible

    refreshed_manifest = SceneManifest("run", 2, nodes, (geometry,), cameras)
    refreshed_frame = SceneFrame(
        run_id="run",
        scene_revision=2,
        sequence=2,
        sim_step=2,
        sim_time=0.02,
        node_ids=tuple(node.node_id for node in nodes),
        positions=frame.positions + 1.0,
        wxyz=frame.wxyz,
        visible=frame.visible,
        camera_ids=frame.camera_ids,
        camera_positions=frame.camera_positions,
        camera_wxyz=frame.camera_wxyz,
    )
    backend.publish_manifest(refreshed_manifest)
    assert backend.publish_frame(refreshed_frame)

    assert server.scene.mesh_uploads == 1
    assert server.scene.mesh_handles[0] is original_handle
    assert server.gui.checkboxes["Environment 1"].value is False
    np.testing.assert_allclose(original_handle.batched_opacities, [1.0, 0.0])

    backend.publish_manifest(SceneManifest("run", 3, (), ()))
    assert original_handle.removed
    assert all(handle.removed for handle in server.scene.camera_handles[:2])
    backend.stop()

    assert server.scene.mesh_uploads == 1
    assert server.stopped


def test_viser_backend_groups_sensor_and_record_camera_previews() -> None:
    server = _Server()
    backend = ViserBackend(ViserServerCfg(port=8765), server_factory=lambda **_: server)
    cameras = tuple(
        CameraSpec(
            camera_id=f"env:0/camera:{sensor_uid}",
            sensor_uid=sensor_uid,
            env_id=0,
            path=f"/envs/0/cameras/{sensor_uid}",
            fov_y=0.8,
            aspect=4.0 / 3.0,
            near=0.01,
            far=10.0,
            role=role,
        )
        for sensor_uid, role in (
            ("cam_high", "sensor"),
            ("record_camera", "record"),
        )
    )
    manifest = SceneManifest("run", 1, (), (), cameras)

    backend.start()
    backend.publish_manifest(manifest)

    preview_folder = server.gui.folders["RGB previews"]
    record_folder = server.gui.folders["Record cameras"]
    sensor_folder = server.gui.folders["Sensor cameras"]
    assert preview_folder.expand_by_default is True
    assert preview_folder.visible is True
    assert record_folder.parent_folder == "RGB previews"
    assert sensor_folder.parent_folder == "RGB previews"
    assert record_folder.expand_by_default is True
    assert sensor_folder.expand_by_default is True
    previews = {
        handle.label: handle
        for handle in server.gui.image_handles
        if not handle.removed and handle.visible
    }
    assert previews["record_camera RGB"].parent_folder == "Record cameras"
    assert previews["cam_high RGB"].parent_folder == "Sensor cameras"

    image_frame = CameraImageFrame(
        run_id="run",
        scene_revision=1,
        sequence=1,
        sim_step=1,
        sim_time=0.01,
        images=tuple(
            CameraImage(
                camera_id=camera.camera_id,
                image=np.full((2, 3, 3), index + 1, dtype=np.uint8),
            )
            for index, camera in enumerate(cameras)
        ),
    )
    assert backend.publish_camera_images(image_frame)
    previews = {
        handle.label: handle.image
        for handle in server.gui.image_handles
        if not handle.removed
    }
    assert np.all(previews["cam_high RGB"] == 1)
    assert np.all(previews["record_camera RGB"] == 2)

    rgb_preview = server.gui.checkboxes["RGB previews"]
    rgb_preview.callback(SimpleNamespace(target=SimpleNamespace(value=False)))
    backend.poll()
    assert preview_folder.visible is False
    assert record_folder.visible is False
    assert sensor_folder.visible is False
    assert not any(
        not handle.removed and handle.visible for handle in server.gui.image_handles
    )
    backend.stop()


def test_viser_backend_replay_slider_emits_client_seek_once() -> None:
    server = _Server()
    backend = ViserBackend(
        ViserServerCfg(port=8765),
        server_factory=lambda **_: server,
        allow_commands=True,
    )
    commands: list[int] = []
    backend.set_replay_control_command_sink(commands.append)

    backend.start()
    backend.publish_manifest(SceneManifest("run", 1, (), ()))
    backend.publish_replay_control(
        step=REPLAY_INITIAL_STEP,
        max_step=REPLAY_MAX_STEP,
        visible=True,
    )
    slider = server.gui.sliders["Frame"]
    slider.callback(
        SimpleNamespace(
            client_id="client-a",
            target=SimpleNamespace(value=REPLAY_TARGET_STEP),
        )
    )
    backend.poll()

    assert commands == [REPLAY_TARGET_STEP]
    backend.stop()


def test_viser_backend_ignores_server_originated_replay_slider_update() -> None:
    """Viser invokes callbacks with no client when backend code sets value."""
    server = _Server()
    backend = ViserBackend(
        ViserServerCfg(port=8765),
        server_factory=lambda **_: server,
        allow_commands=True,
    )
    commands: list[int] = []
    backend.set_replay_control_command_sink(commands.append)

    backend.start()
    backend.publish_manifest(SceneManifest("run", 1, (), ()))
    backend.publish_replay_control(
        step=REPLAY_INITIAL_STEP,
        max_step=REPLAY_MAX_STEP,
        visible=True,
    )
    slider = server.gui.sliders["Frame"]
    slider.callback(
        SimpleNamespace(
            client_id=None,
            target=SimpleNamespace(value=REPLAY_TARGET_STEP),
        )
    )
    backend.poll()

    assert commands == []
    backend.stop()


def test_viser_backend_replay_slider_tracks_progress_and_hides() -> None:
    server = _Server()
    backend = ViserBackend(ViserServerCfg(port=8765), server_factory=lambda **_: server)

    backend.start()
    backend.publish_manifest(SceneManifest("run", 1, (), ()))
    backend.publish_replay_control(
        step=REPLAY_INITIAL_STEP,
        max_step=REPLAY_MAX_STEP,
        visible=True,
    )
    folder = server.gui.folders["Replay control"]
    slider = server.gui.sliders["Frame"]
    backend.publish_replay_control(
        step=REPLAY_TARGET_STEP,
        max_step=REPLAY_MAX_STEP,
        visible=True,
    )
    assert slider.value == REPLAY_TARGET_STEP

    backend.publish_replay_control(
        step=REPLAY_TARGET_STEP,
        max_step=REPLAY_MAX_STEP,
        visible=False,
    )
    assert folder.removed is True
    assert slider.removed is True
    backend.stop()


def test_viser_backend_batches_large_scenes_without_per_env_gui_nodes() -> None:
    num_envs = 1024
    server = _Server()
    backend = ViserBackend(ViserServerCfg(port=8765), server_factory=lambda **_: server)
    geometry = MeshGeometry(
        geometry_id="sha256:large-batch",
        vertices=np.array(
            [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]],
            dtype=np.float32,
        ),
        faces=np.array([[0, 1, 2]], dtype=np.uint32),
    )
    nodes = tuple(
        SceneNode(
            node_id=f"env:{env_id}/robot:robot/link:base",
            path=f"/envs/{env_id}/robots/robot/links/base",
            parent_id=f"env:{env_id}/robot:robot",
            env_id=env_id,
            kind="robot_link",
            geometry_id=geometry.geometry_id,
        )
        for env_id in range(num_envs)
    )
    positions = np.zeros((num_envs, 3), dtype=np.float32)
    positions[:, 0] = np.arange(num_envs, dtype=np.float32)
    frame = SceneFrame(
        run_id="large",
        scene_revision=1,
        sequence=1,
        sim_step=1,
        sim_time=0.01,
        node_ids=tuple(node.node_id for node in nodes),
        positions=positions,
        wxyz=np.tile(
            np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            (num_envs, 1),
        ),
        visible=np.ones((num_envs,), dtype=np.bool_),
    )

    backend.start()
    backend.publish_manifest(SceneManifest("large", 1, nodes, (geometry,)))
    assert backend.publish_frame(frame)

    assert server.scene.mesh_uploads == 1
    handle = server.scene.mesh_handles[0]
    assert handle.batched_positions.shape == (num_envs, 3)
    assert "Show all environments" in server.gui.checkboxes
    assert "Environment 1023" not in server.gui.checkboxes

    show_all = server.gui.checkboxes["Show all environments"]
    show_all.callback(SimpleNamespace(target=SimpleNamespace(value=False)))
    backend.poll()
    assert np.count_nonzero(handle.batched_opacities) == 1

    selected = server.gui.dropdowns["Selected environment"]
    selected.callback(SimpleNamespace(target=SimpleNamespace(value="17")))
    backend.poll()
    assert handle.batched_opacities[17] == 1.0
    assert np.count_nonzero(handle.batched_opacities) == 1
    backend.stop()


def test_viser_backend_recreates_dynamic_mesh_only_for_vertex_updates() -> None:
    server = _Server()
    backend = ViserBackend(ViserServerCfg(port=8765), server_factory=lambda **_: server)
    vertices = np.array(
        [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]],
        dtype=np.float32,
    )
    geometry = MeshGeometry(
        geometry_id="sha256:cloth",
        vertices=vertices,
        faces=np.array([[0, 1, 2]], dtype=np.uint32),
    )
    node = SceneNode(
        node_id="env:0/cloth:flag",
        path="/envs/0/cloth_objects/flag",
        parent_id="env:0",
        env_id=0,
        kind="cloth_object",
        geometry_id=geometry.geometry_id,
        dynamic_geometry=True,
    )
    manifest = SceneManifest("run", 1, (node,), (geometry,))

    def make_frame(
        sequence: int,
        dynamic_meshes: tuple[DynamicMeshUpdate, ...] = (),
    ) -> SceneFrame:
        return SceneFrame(
            run_id="run",
            scene_revision=1,
            sequence=sequence,
            sim_step=sequence,
            sim_time=sequence * 0.01,
            node_ids=(node.node_id,),
            positions=np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
            wxyz=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            visible=np.ones((1,), dtype=np.bool_),
            dynamic_meshes=dynamic_meshes,
        )

    backend.start()
    backend.publish_manifest(manifest)
    initial_handle = server.scene.dynamic_mesh_handles[-1]

    assert backend.publish_frame(make_frame(1))
    assert server.scene.dynamic_mesh_uploads == 1
    np.testing.assert_allclose(initial_handle.position, [1.0, 2.0, 3.0])

    updated_vertices = vertices + np.array([0.0, 0.0, 0.2], dtype=np.float32)
    assert backend.publish_frame(
        make_frame(
            2,
            (DynamicMeshUpdate(node_id=node.node_id, vertices=updated_vertices),),
        )
    )
    updated_handle = server.scene.dynamic_mesh_handles[-1]
    assert initial_handle.removed
    assert server.scene.dynamic_mesh_uploads == 2
    np.testing.assert_allclose(updated_handle.vertices, updated_vertices)
    np.testing.assert_allclose(updated_handle.position, [1.0, 2.0, 3.0])

    environment_zero = server.gui.checkboxes["Environment 0"]
    environment_zero.callback(SimpleNamespace(target=SimpleNamespace(value=False)))
    backend.poll()
    assert not updated_handle.visible

    backend.publish_manifest(SceneManifest("run", 2, (), ()))
    assert updated_handle.removed
    backend.stop()


def test_viser_backend_emits_owned_gizmo_drag_commands() -> None:
    server = _Server()
    commands = []
    backend = ViserBackend(
        ViserServerCfg(port=8765),
        server_factory=lambda **_: server,
        allow_commands=True,
    )
    backend.set_gizmo_command_sink(commands.append)
    spec = GizmoSpec(
        gizmo_id="cube",
        target_uid="cube",
        target_type="rigid_object",
        control_part=None,
        env_id=0,
        path="/interactions/gizmos/cube",
    )
    manifest = SceneManifest("run", 1, (), (), gizmos=(spec,))
    frame = SceneFrame(
        run_id="run",
        scene_revision=1,
        sequence=1,
        sim_step=1,
        sim_time=0.01,
        node_ids=(),
        positions=np.empty((0, 3), dtype=np.float32),
        wxyz=np.empty((0, 4), dtype=np.float32),
        visible=np.empty((0,), dtype=np.bool_),
        gizmos=(
            GizmoState(
                gizmo_id="cube",
                position=np.array([0.0, 0.0, 1.0], dtype=np.float32),
                wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            ),
        ),
    )

    backend.start()
    backend.publish_manifest(manifest)
    assert backend.publish_frame(frame)
    handle = server.scene.transform_controls[0]

    def event(client_id: str, position: list[float]) -> SimpleNamespace:
        return SimpleNamespace(
            client_id=client_id,
            target=SimpleNamespace(
                position=np.asarray(position, dtype=np.float32),
                wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            ),
        )

    handle.drag_start_callback(event("client-a", [0.0, 0.0, 1.0]))
    handle.drag_start_callback(event("client-b", [5.0, 0.0, 1.0]))
    handle.update_callback(event("client-a", [0.2, 0.0, 1.0]))
    backend.poll()

    assert [(command.client_id, command.phase) for command in commands] == [
        ("client-a", "start"),
        ("client-a", "update"),
    ]

    handle.position = np.array([0.2, 0.0, 1.0], dtype=np.float32)
    assert backend.publish_frame(frame)
    np.testing.assert_allclose(handle.position, [0.2, 0.0, 1.0])

    handle.drag_end_callback(event("client-a", [0.2, 0.0, 1.0]))
    backend.poll()
    assert commands[-1].phase == "end"

    assert backend.publish_frame(frame)
    np.testing.assert_allclose(handle.position, [0.0, 0.0, 1.0])

    handle.drag_start_callback(event("client-a", [0.0, 0.0, 1.0]))
    handle.update_callback(event("client-a", [0.4, 0.0, 1.0]))
    backend.poll()
    server.disconnect_callback(SimpleNamespace(client_id="client-a"))
    backend.poll()
    assert commands[-1].phase == "end"
    np.testing.assert_allclose(commands[-1].position, [0.4, 0.0, 1.0])
    backend.stop()


def _unit_cube_geometry() -> MeshGeometry:
    vertices = np.array(
        [
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 6, 5],
            [4, 7, 6],
            [0, 4, 5],
            [0, 5, 1],
            [2, 6, 7],
            [2, 7, 3],
            [1, 5, 6],
            [1, 6, 2],
            [0, 3, 7],
            [0, 7, 4],
        ],
        dtype=np.uint32,
    )
    return MeshGeometry(geometry_id="cube", vertices=vertices, faces=faces)


def _make_pickable_scene() -> tuple[SceneManifest, SceneFrame]:
    node = SceneNode(
        node_id="env:0/rigid:cube",
        path="/envs/0/rigid_objects/cube",
        parent_id=None,
        env_id=0,
        kind="rigid_object",
        geometry_id="cube",
    )
    manifest = SceneManifest("run", 1, (node,), (_unit_cube_geometry(),))
    frame = SceneFrame(
        run_id="run",
        scene_revision=1,
        sequence=1,
        sim_step=1,
        sim_time=0.01,
        node_ids=("env:0/rigid:cube",),
        positions=np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
        wxyz=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        visible=np.array([True], dtype=np.bool_),
    )
    return manifest, frame


def _make_pick_backend() -> tuple[object, object, list]:
    server = _Server()
    pick_commands: list = []
    backend = ViserBackend(
        ViserServerCfg(port=8765),
        server_factory=lambda **_: server,
        allow_commands=True,
    )
    backend.set_pick_command_sink(pick_commands.append)
    return backend, server, pick_commands


def test_viser_backend_pick_enqueues_command_when_enabled() -> None:
    backend, server, pick_commands = _make_pick_backend()
    manifest, frame = _make_pickable_scene()

    backend.start()
    backend.publish_manifest(manifest)
    assert backend.publish_frame(frame)

    # Inactive picking must not capture pointer drags from camera controls.
    assert server.scene.pointer_callbacks == []
    assert pick_commands == []

    server.gui.checkboxes["Enable click-to-pick Gizmo"].callback(
        SimpleNamespace(target=SimpleNamespace(value=True))
    )
    backend.poll()

    click_callback = server.scene.pointer_callbacks[0][1]
    click_callback(
        SimpleNamespace(
            client_id="client-a",
            ray_origin=np.array([0.0, 0.0, 5.0], dtype=np.float32),
            ray_direction=np.array([0.0, 0.0, -1.0], dtype=np.float32),
        )
    )

    backend.poll()
    assert len(pick_commands) == 1
    command = pick_commands[0]
    assert command.node_id == "env:0/rigid:cube"
    assert command.client_id == "client-a"
    backend.stop()


def test_viser_backend_pick_miss_enqueues_empty_command() -> None:
    backend, server, pick_commands = _make_pick_backend()
    manifest, frame = _make_pickable_scene()

    backend.start()
    backend.publish_manifest(manifest)
    assert backend.publish_frame(frame)

    server.gui.checkboxes["Enable click-to-pick Gizmo"].callback(
        SimpleNamespace(target=SimpleNamespace(value=True))
    )
    backend.poll()

    click_callback = server.scene.pointer_callbacks[0][1]
    # Ray off to the side misses the cube.
    click_callback(
        SimpleNamespace(
            client_id="client-a",
            ray_origin=np.array([5.0, 5.0, 5.0], dtype=np.float32),
            ray_direction=np.array([0.0, 0.0, -1.0], dtype=np.float32),
        )
    )

    backend.poll()
    assert len(pick_commands) == 1
    assert pick_commands[0].node_id is None
    backend.stop()


@pytest.mark.parametrize("node_count", [1, 2])
def test_picker_waits_for_matching_frame_after_topology_change(node_count: int) -> None:
    backend, server, commands = _make_pick_backend()
    manifest, frame = _make_pickable_scene()
    backend.start()
    try:
        backend.publish_manifest(manifest)
        assert backend.publish_frame(frame)
        server.gui.checkboxes["Enable click-to-pick Gizmo"].callback(
            SimpleNamespace(target=SimpleNamespace(value=True))
        )
        backend.poll()
        event = SimpleNamespace(
            client_id="client-a",
            ray_origin=np.array([0.0, 0.0, 5.0]),
            ray_direction=np.array([0.0, 0.0, -1.0]),
        )
        nodes = tuple(
            replace(manifest.nodes[0], node_id=f"env:0/rigid:new{index}")
            for index in range(node_count)
        )
        backend.publish_manifest(replace(manifest, scene_revision=2, nodes=nodes))
        server.scene.pointer_callbacks[0][1](event)
        backend.poll()
        # Neither select a new node using old transforms nor detach an active
        # gizmo as if this temporary absence of pose data were an empty click.
        assert commands == []
        assert not backend.publish_frame(frame)
        backend.publish_frame(
            replace(
                frame,
                scene_revision=2,
                node_ids=tuple(node.node_id for node in nodes),
                positions=np.zeros((node_count, 3), dtype=np.float32),
                wxyz=np.tile([1.0, 0.0, 0.0, 0.0], (node_count, 1)),
                visible=np.ones(node_count, dtype=np.bool_),
            )
        )
        server.scene.pointer_callbacks[0][1](event)
        backend.poll()
        assert commands[-1].node_id == nodes[0].node_id
        assert commands[-1].scene_revision == 2
    finally:
        backend.stop()


def test_viser_backend_disabling_pick_clears_picker_gizmo() -> None:
    backend, server, pick_commands = _make_pick_backend()
    manifest, frame = _make_pickable_scene()

    backend.start()
    backend.publish_manifest(manifest)
    assert backend.publish_frame(frame)

    server.gui.checkboxes["Enable click-to-pick Gizmo"].callback(
        SimpleNamespace(target=SimpleNamespace(value=True))
    )
    backend.poll()
    assert backend._pick_enabled is True

    server.gui.checkboxes["Enable click-to-pick Gizmo"].callback(
        SimpleNamespace(target=SimpleNamespace(value=False))
    )
    backend.poll()

    assert backend._pick_enabled is False
    assert server.scene.pointer_callbacks == []
    # Disabling emits an empty pick so the simulation releases the gizmo.
    backend.poll()
    assert len(pick_commands) == 1
    assert pick_commands[0].node_id is None
    backend.stop()


@pytest.mark.parametrize("allow_commands", [False, True])
def test_viser_backend_start_does_not_capture_camera_drags(
    allow_commands: bool,
) -> None:
    server = _Server()
    backend = ViserBackend(
        ViserServerCfg(port=8765),
        server_factory=lambda **_: server,
        allow_commands=allow_commands,
    )
    backend.start()
    try:
        assert server.scene.pointer_callbacks == []
    finally:
        backend.stop()


def test_viser_backend_pick_can_be_reenabled_without_duplicate_callbacks() -> None:
    backend, server, commands = _make_pick_backend()
    manifest, frame = _make_pickable_scene()
    backend.start()
    try:
        backend.publish_manifest(manifest)
        backend.publish_frame(frame)
        for enabled in (True, True, False, False, True):
            server.gui.checkboxes["Enable click-to-pick Gizmo"].callback(
                SimpleNamespace(target=SimpleNamespace(value=enabled))
            )
            backend.poll()
            assert len(server.scene.pointer_callbacks) == int(enabled)
        commands.clear()
        server.scene.pointer_callbacks[0][1](
            SimpleNamespace(
                client_id="client-a",
                ray_origin=np.array([0.0, 0.0, 5.0]),
                ray_direction=np.array([0.0, 0.0, -1.0]),
            )
        )
        backend.poll()
        assert len(commands) == 1
        assert commands[0].node_id == "env:0/rigid:cube"
    finally:
        backend.stop()


def test_viser_backend_keeps_gizmos_read_only_without_command_permission() -> None:
    server = _Server()
    backend = ViserBackend(
        ViserServerCfg(port=8765),
        server_factory=lambda **_: server,
    )
    spec = GizmoSpec(
        gizmo_id="cube",
        target_uid="cube",
        target_type="rigid_object",
        control_part=None,
        env_id=0,
        path="/interactions/gizmos/cube",
    )

    backend.start()
    backend.publish_manifest(SceneManifest("run", 1, (), (), gizmos=(spec,)))

    assert not server.scene.transform_controls
    backend.stop()


def test_viser_backend_controls_articulation_joints_in_display_units() -> None:
    server = _Server()
    commands = []
    backend = ViserBackend(
        ViserServerCfg(port=8765),
        server_factory=lambda **_: server,
        allow_commands=True,
    )
    backend.set_joint_control_command_sink(commands.append)
    revolute = JointControlSpec(
        control_id="door-hinge",
        articulation_uid="door",
        env_id=0,
        joint_id=0,
        joint_name="base_to_lower_arm",
        joint_type="revolute",
        lower=-np.pi / 2.0,
        upper=np.pi / 2.0,
        step=np.pi / 180.0,
        initial_value=0.0,
    )
    prismatic = JointControlSpec(
        control_id="door-slide",
        articulation_uid="door",
        env_id=0,
        joint_id=1,
        joint_name="slide",
        joint_type="prismatic",
        lower=0.0,
        upper=None,
        step=0.001,
        initial_value=0.2,
    )

    def frame(
        sequence: int,
        hinge_value: float,
        applied_sequence: int,
    ) -> SceneFrame:
        return SceneFrame(
            run_id="run",
            scene_revision=1,
            sequence=sequence,
            sim_step=sequence,
            sim_time=sequence * 0.01,
            node_ids=(),
            positions=np.empty((0, 3), dtype=np.float32),
            wxyz=np.empty((0, 4), dtype=np.float32),
            visible=np.empty((0,), dtype=np.bool_),
            joint_controls=(
                JointControlState(
                    "door-hinge",
                    value=hinge_value,
                    applied_sequence=applied_sequence,
                ),
                JointControlState("door-slide", value=0.2),
            ),
        )

    backend.start()
    backend.publish_manifest(
        SceneManifest(
            "run",
            1,
            (),
            (),
            joint_controls=(revolute, prismatic),
        )
    )
    assert backend.publish_frame(frame(1, -1.0e-9, 0))

    hinge = server.gui.sliders["lower arm (°)"]
    slide = server.gui.numbers["slide (m)"]
    assert hinge.min == -90.0
    assert hinge.max == 90.0
    assert hinge.step == 1.0
    assert hinge.value == 0.0
    assert not np.signbit(hinge.value)
    assert hinge.marks == ()
    assert "base_to_lower_arm" in hinge.hint
    assert "range -90.00 … 90.00 °" in hinge.hint
    assert slide.min == 0.0
    assert slide.max is None

    hinge.value = 45.0
    hinge.callback(SimpleNamespace(client_id="client-a", target=hinge))
    backend.poll()

    assert len(commands) == 1
    assert commands[0].control_id == "door-hinge"
    np.testing.assert_allclose(commands[0].value, np.pi / 4.0)

    assert backend.publish_frame(frame(2, 0.0, 0))
    assert hinge.value == 45.0
    assert backend.publish_frame(frame(3, np.pi / 6.0, commands[0].sequence))
    np.testing.assert_allclose(hinge.value, 30.0)

    reset = server.gui.buttons["Reset articulation"]
    reset.callback(SimpleNamespace(client_id="client-a"))
    backend.poll()
    assert commands[-2].control_id == "door-hinge"
    assert commands[-2].value == 0.0
    assert commands[-1].control_id == "door-slide"
    assert commands[-1].value == 0.2
    backend.stop()


def test_viser_backend_disambiguates_compact_joint_labels() -> None:
    specs = tuple(
        JointControlSpec(
            control_id=f"arm-{joint_id}",
            articulation_uid="robot",
            env_id=0,
            joint_id=joint_id,
            joint_name=joint_name,
            joint_type="revolute",
            lower=-1.0,
            upper=1.0,
            step=np.pi / 180.0,
            initial_value=0.0,
        )
        for joint_id, joint_name in enumerate(("base_to_arm", "shoulder_to_arm"))
    )

    assert ViserBackend._joint_control_labels(specs) == {
        "arm-0": "arm [0] (°)",
        "arm-1": "arm [1] (°)",
    }


def test_marker_only_environment_gets_controls_and_keeps_hidden_state():
    server = _Server()
    backend = ViserBackend(ViserServerCfg(port=8765), server_factory=lambda **_: server)
    backend.start()
    backend.publish_manifest(SceneManifest("run", 1, (), ()))
    frame = _empty_frame_with_mesh(_mesh_marker(env_id=7), 1)
    assert backend.publish_frame(frame)
    handle = server.scene.dynamic_mesh_handles[-1]
    assert "Environment 7" in server.gui.checkboxes
    checkbox = server.gui.checkboxes["Environment 7"]
    checkbox.callback(SimpleNamespace(target=SimpleNamespace(value=False)))
    backend.poll()
    assert not handle.visible
    assert backend.publish_frame(replace(frame, sequence=2))
    assert server.gui.checkboxes["Environment 7"] is checkbox
    assert not handle.visible
    backend.stop()


def test_marker_environment_stays_hidden_after_last_scene_node_is_removed():
    server = _Server()
    backend = ViserBackend(ViserServerCfg(port=8765), server_factory=lambda **_: server)
    geometry = MeshGeometry(
        "env-geometry",
        np.empty((0, 3), dtype=np.float32),
        np.empty((0, 3), dtype=np.uint32),
    )
    node = SceneNode(
        node_id="env:0/rigid:empty",
        path="/envs/0/rigid_objects/empty",
        parent_id="env:0",
        env_id=0,
        kind="rigid_object",
        geometry_id=geometry.geometry_id,
    )
    backend.start()
    backend.publish_manifest(SceneManifest("run", 1, (node,), (geometry,)))
    frame = replace(
        _empty_frame_with_mesh(_mesh_marker(), 1),
        node_ids=(node.node_id,),
        positions=np.zeros((1, 3), dtype=np.float32),
        wxyz=np.array([[1, 0, 0, 0]], dtype=np.float32),
        visible=np.ones(1, dtype=bool),
    )
    assert backend.publish_frame(frame)
    handle = server.scene.dynamic_mesh_handles[-1]
    server.gui.checkboxes["Environment 0"].callback(
        SimpleNamespace(target=SimpleNamespace(value=False))
    )
    backend.poll()
    backend.publish_manifest(SceneManifest("run", 2, (), ()))
    assert "Environment 0" in server.gui.checkboxes
    assert backend.publish_frame(
        replace(_empty_frame_with_mesh(_mesh_marker(), 2), scene_revision=2)
    )
    assert not handle.visible
    assert server.gui.checkboxes["Environment 0"].value is False
    backend.stop()


def test_marker_only_many_environments_use_selection_and_world_markers_stay_visible():
    server = _Server()
    backend = ViserBackend(ViserServerCfg(port=8765), server_factory=lambda **_: server)
    backend.start()
    backend.publish_manifest(SceneManifest("run", 1, (), ()))
    count = backend._INDIVIDUAL_ENV_CONTROL_LIMIT + 1
    markers = tuple(
        replace(_mesh_marker(env_id=i), overlay_id=f"marker-{i}") for i in range(count)
    )
    world_marker = replace(_mesh_marker(env_id=None), overlay_id="world-marker")
    frame = replace(
        _empty_frame_with_mesh(None, 1),
        overlays=SceneOverlays(meshes=(*markers, world_marker)),
    )
    assert backend.publish_frame(frame)
    server.gui.checkboxes["Show all environments"].callback(
        SimpleNamespace(target=SimpleNamespace(value=False))
    )
    server.gui.dropdowns["Selected environment"].callback(
        SimpleNamespace(target=SimpleNamespace(value="3"))
    )
    backend.poll()
    handles = server.scene.dynamic_mesh_handles[-count - 1 :]
    assert [h.visible for h in handles] == [i == 3 for i in range(count)] + [True]
    assert backend.publish_frame(replace(frame, sequence=2))
    assert [h.visible for h in handles] == [i == 3 for i in range(count)] + [True]
    assert backend.publish_frame(_empty_frame_with_mesh(world_marker, 3))
    assert not backend._env_visibility
    assert server.scene.dynamic_mesh_handles[-1].visible
    backend.stop()


def test_marker_removal_reselects_and_shows_existing_scene_mesh():
    server = _Server()
    backend = ViserBackend(ViserServerCfg(port=8765), server_factory=lambda **_: server)
    geometry = MeshGeometry(
        "static-geometry",
        np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
        np.array([[0, 1, 2]], dtype=np.uint32),
    )
    node = SceneNode(
        "static", "/envs/0/static", "env:0", 0, "rigid_object", geometry.geometry_id
    )
    markers = tuple(
        replace(_mesh_marker(env_id=i), overlay_id=f"marker-{i}")
        for i in range(1, backend._INDIVIDUAL_ENV_CONTROL_LIMIT + 2)
    )
    frame = replace(
        _empty_frame_with_mesh(None, 1),
        node_ids=(node.node_id,),
        positions=np.zeros((1, 3), dtype=np.float32),
        wxyz=np.array([[1, 0, 0, 0]], dtype=np.float32),
        visible=np.ones(1, dtype=bool),
        overlays=SceneOverlays(meshes=markers),
    )
    backend.start()
    backend.publish_manifest(SceneManifest("run", 1, (node,), (geometry,)))
    assert backend.publish_frame(frame)
    handle = server.scene.mesh_handles[0]
    server.gui.checkboxes["Show all environments"].callback(
        SimpleNamespace(target=SimpleNamespace(value=False))
    )
    server.gui.dropdowns["Selected environment"].callback(
        SimpleNamespace(target=SimpleNamespace(value="3"))
    )
    backend.poll()
    np.testing.assert_array_equal(handle.batched_opacities, [0])
    for sequence in (2, 3):
        assert backend.publish_frame(
            replace(
                frame,
                sequence=sequence,
                overlays=SceneOverlays(
                    meshes=tuple(m for m in markers if m.env_id != 3)
                ),
            )
        )
        assert server.gui.dropdowns["Selected environment"].value == "0"
        np.testing.assert_array_equal(handle.batched_opacities, [1])
    backend.stop()


def test_scene_preview_buttons_only_emit_commands_and_survive_manifest_refresh():
    server = _Server()
    backend = ViserBackend(
        ViserServerCfg(), server_factory=lambda **_: server, allow_commands=True
    )
    commands = []
    backend.set_preview_command_sink(commands.append)
    backend.start()
    try:
        backend.publish_manifest(SceneManifest("run", 1, (), ()))
        backend.publish_preview_control(running=False, steps=0, visible=True)
        for label in ("Play", "Pause", "Step", "Reset to source", "Stop"):
            server.gui.buttons[label].callback(SimpleNamespace(client_id="client-a"))
        assert commands == ["play", "pause", "step", "reset", "stop"]
        backend.publish_manifest(SceneManifest("run", 2, (), ()))
        backend.publish_preview_control(running=True, steps=3, visible=True)
        server.gui.buttons["Pause"].callback(SimpleNamespace(client_id="client-a"))
        assert commands[-1] == "pause"
        backend.publish_preview_control(running=False, steps=3, visible=False)
    finally:
        backend.stop()
