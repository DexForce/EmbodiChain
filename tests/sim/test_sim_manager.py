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

from contextlib import nullcontext
import gc
import queue
import threading
import weakref

from pathlib import Path

from types import SimpleNamespace
from unittest.mock import MagicMock, call

import dexsim
import numpy as np
import pytest
import torch


import embodichain.lab.sim.sim_manager as sim_manager_module
import embodichain.lab.visualization as visualization_module
from embodichain.lab.sim.cfg import (
    ArticulationCfg,
    CableObjectCfg,
    DefaultPhysicsCfg,
    DenoisingCfg,
    DLSSCfg,
    LightCfg,
    MarkerCfg,
    NewtonPhysicsCfg,
    RenderCfg,
    RobotCfg,
    RobotPresetCfg,
    SurfaceDeformableObjectCfg,
)
from embodichain.lab.sim.profiler import Profiler
from embodichain.lab.sim.physics import DefaultPhysicsBackend, NewtonPhysicsBackend
from embodichain.lab.sim.sim_manager import (
    SimulationManager,
    SimulationManagerCfg,
    _WindowRecordState,
)
from embodichain.lab.sim.sensors import Camera, CameraCfg, StereoCamera, StereoCameraCfg
from embodichain.lab.sim.sensors.stereo import PairCameraView
from embodichain.lab.sim.spawn.scene import SpawnScene
from embodichain.lab.visualization import (
    GizmoCommand,
    PickCommand,
    PointCloudOverlay,
    SceneOverlays,
    VisualizationCfg,
)
from embodichain.utils import configclass

DEFAULT_LOOK_AT = (
    (2.6, -2.2, 1.6),
    (0.0, 0.0, 0.45),
    (0.0, 0.0, 1.0),
)

pytestmark = pytest.mark.no_sim


@pytest.mark.parametrize(
    ("requested", "override", "demand", "consumer", "expected"),
    [
        ("auto", "auto", False, None, "no-render"),
        ("auto", "auto", True, None, "hybrid"),
        ("auto", "auto", None, None, "hybrid"),
        ("auto", "auto", False, "window", "hybrid"),
        ("auto", "auto", False, "viser", "hybrid"),
        ("auto", "auto", False, "sync", "hybrid"),
        ("auto", "fast-rt", False, None, "fast-rt"),
        ("auto", "no-render", True, None, "no-render"),
        ("hybrid", "auto", False, None, "hybrid"),
        ("fast-rt", "auto", False, None, "fast-rt"),
        ("rt", "auto", False, None, "rt"),
        ("no-render", "hybrid", True, None, "no-render"),
    ],
)
@pytest.mark.parametrize("task_launcher", [False, True])
def test_auto_renderer_respects_demand_and_overrides(
    requested,
    override,
    demand,
    consumer,
    expected,
    task_launcher,
    monkeypatch,
    tmp_path,
) -> None:
    from embodichain.lab.sim import cfg

    from embodichain.lab.sim.utility.render_utils import (
        _native_auto_renderer,
        select_default_renderer,
    )

    monkeypatch.setattr(SimulationManager, "_get_process_renderer", lambda: None)
    monkeypatch.setattr(cfg, "DEFAULT_RENDERER", override)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "NVIDIA RTX 4090")
    selector = MagicMock(wraps=select_default_renderer)
    if task_launcher and requested == override == "auto" and expected == "hybrid":
        expected = "fast-rt"
    monkeypatch.setattr(
        "embodichain.lab.sim.utility.render_utils.select_default_renderer", selector
    )
    config = SimulationManagerCfg(
        headless=consumer != "window",
        render_cfg=RenderCfg(renderer=requested),
        physics_cfg=NewtonPhysicsCfg(sync_to_renderer=consumer == "sync"),
        visualization=VisualizationCfg(
            backend="viser" if consumer == "viser" else "none"
        ),
    )
    manager = SimpleNamespace(
        _requires_native_renderer=demand,
        _material_cache_dir=tmp_path,
        physics=SimpleNamespace(configure_world=lambda *_: None),
    )
    scope = _native_auto_renderer("fast-rt") if task_launcher else nullcontext()
    with scope:
        world = SimulationManager._convert_sim_config(manager, config)
    assert config.render_cfg.renderer == expected
    assert world.renderer == RenderCfg(renderer=expected).to_dexsim_flags()
    auto_no_render = requested == override == "auto" and expected == "no-render"
    assert selector.call_count == int(requested == "auto" and not auto_no_render)
    assert cfg.DEFAULT_RENDERER == override
    if auto_no_render:
        assert manager._renderer_selection_reason == "no native render consumers"


def test_auto_no_render_is_resolved_before_world_construction(monkeypatch) -> None:
    from embodichain.lab.sim import cfg

    monkeypatch.setattr(cfg, "DEFAULT_RENDERER", "auto")
    monkeypatch.setattr(SimulationManager, "_get_process_renderer", lambda: None)
    monkeypatch.setattr(SimulationManager, "_instances", {})
    monkeypatch.setattr(sim_manager_module, "_initialize_warp_runtime", lambda _: None)

    def fail_world(_config):
        assert SimulationManager._instances[0]._requested_renderer == "auto"
        raise RuntimeError("stop before native initialization")

    create_world = MagicMock(side_effect=fail_world)
    monkeypatch.setattr(dexsim, "World", create_world)
    config = SimulationManagerCfg(headless=True, startup_summary="off")
    with pytest.raises(RuntimeError, match="stop before native initialization"):
        SimulationManager(config, requires_native_renderer=False)
    world_config = create_world.call_args.args[0]
    assert world_config.renderer == dexsim.types.Renderer.NORENDER
    assert SimulationManager._instances == {}


def test_undeclared_camera_error_explains_how_to_reserve_rendering() -> None:
    manager = SimpleNamespace(has_native_renderer=False)
    with pytest.raises(RuntimeError, match="Explicitly select renderer='hybrid'"):
        SimulationManager._require_native_renderer(manager, "Native cameras")


@pytest.mark.parametrize(
    "renderer,residency",
    [("rt", "fixed"), ("fast-rt", "fixed"), ("rt", "lazy"), ("fast-rt", "prewarm")],
)
def test_render_pipeline_residency_preserves_target_denoising(
    renderer: str, residency: str
) -> None:
    from dexsim.types import Renderer, RTRenderMode

    requested = RenderCfg.from_dict(
        {
            "renderer": renderer,
            "pipeline_residency": residency,
            "denoising": {"window": "off", "offscreen": "optix"},
        }
    )
    cfg = dexsim.WorldConfig()
    requested.apply_to_dexsim_config(cfg)

    startup = Renderer.OFFLINERT if renderer == "rt" else Renderer.FASTRT
    assert cfg.rt_pipeline_config.window.mode == RTRenderMode.RAW
    assert cfg.rt_pipeline_config.offscreen.mode == RTRenderMode.OPTIX_DENOISE
    if not hasattr(cfg, "set_fixed_render_pipeline"):
        assert cfg.renderer == startup
        return
    assert cfg.renderer == Renderer.UNIFIED
    assert cfg.render_pipeline.residency.name.lower() == residency
    assert cfg.render_pipeline.window == cfg.render_pipeline.offscreen == startup
    if residency != "fixed" or renderer == "rt":
        assert cfg.rt_pipeline_config.window.offline_mode == RTRenderMode.RAW
        assert (
            cfg.rt_pipeline_config.offscreen.offline_mode == RTRenderMode.OPTIX_DENOISE
        )


@pytest.mark.parametrize("renderer", ["hybrid", "fast-rt", "rt", "auto"])
@pytest.mark.parametrize("headless", [False, True])
@pytest.mark.parametrize("denoising_mode", ["optix", "dlss"])
def test_convert_sim_config_applies_render_pipeline_for_all_startup_modes(
    renderer: str,
    headless: bool,
    denoising_mode: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Headless and auto-selected renderers retain explicit pipeline settings."""
    monkeypatch.setattr(SimulationManager, "_get_process_renderer", lambda: None)
    monkeypatch.setattr(
        "embodichain.lab.sim.utility.render_utils.select_default_renderer",
        lambda _gpu_id: "hybrid",
    )
    config = SimulationManagerCfg(
        headless=headless,
        sim_device="cpu",
        width=640,
        height=480,
        render_cfg=RenderCfg(
            renderer=renderer,
            denoising=DenoisingCfg(
                window=denoising_mode,
                offscreen="nrd",
            ),
            dlss=DLSSCfg(
                dlss_quality=3,
                target_width=1920,
                target_height=1080,
            ),
        ),
    )
    manager = SimpleNamespace(
        _material_cache_dir=tmp_path,
        physics=SimpleNamespace(configure_world=lambda *_: None),
    )

    world = SimulationManager._convert_sim_config(manager, config)

    expected_window_mode = {
        "optix": dexsim.types.RTRenderMode.OPTIX_DENOISE,
        "dlss": dexsim.types.RTRenderMode.DLSS_RR,
    }[denoising_mode]
    assert world.rt_pipeline_config.window.mode == expected_window_mode
    assert (
        world.rt_pipeline_config.offscreen.mode == dexsim.types.RTRenderMode.NRD_RELAX
    )
    assert world.dlss_config.dlss_quality == 3
    assert world.dlss_config.render_width == world.dlss_config.render_height == 0
    assert (world.win_config.width, world.win_config.height) == (640, 480)
    assert world.open_windows is not headless


class FakeCamera:
    """Simple camera stub for recorder unit tests."""

    def __init__(self) -> None:
        self._is_open = False
        self.last_pose: np.ndarray | None = None
        self.render_count = 0

    def is_open(self) -> bool:
        return self._is_open

    def open_camera(self) -> None:
        self._is_open = True

    def close_camera(self) -> None:
        self._is_open = False

    def set_world_pose(self, pose: np.ndarray) -> None:
        self.last_pose = np.asarray(pose, dtype=np.float32)

    def render(self) -> None:
        self.render_count += 1

    def get_rgb_map(self) -> np.ndarray:
        return np.full((4, 4, 4), 7, dtype=np.uint8)


class FakeWindow:
    """Native-window stub exposing picture and pose readback."""

    def __init__(self, picture: np.ndarray | None) -> None:
        self.picture = picture
        self.pose = np.eye(4, dtype=np.float32)
        self.input_controls: list[object] = []

    def get_picture(self) -> np.ndarray | None:
        return self.picture

    def get_pose_matrix(self) -> np.ndarray:
        return self.pose

    def add_input_control(self, control: object) -> None:
        self.input_controls.append(control)


class FakePointCloud:
    """Point-cloud stub that records native rendering calls."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.points: np.ndarray | None = None
        self.colors: np.ndarray | None = None
        self.point_size: float | None = None

    def add_points(self, points: np.ndarray) -> None:
        self.points = points

    def set_colors(self, colors: np.ndarray) -> None:
        self.colors = colors

    def set_point_size(self, point_size: float) -> None:
        self.point_size = point_size


class FakeThreadRuntime:
    """Runtime loop stub for viewer-timed recording."""

    def __init__(self) -> None:
        self.add_loop_calls: list[tuple[object, float]] = []

    def add_loop(self, callback, time_step: float) -> str:
        self.add_loop_calls.append((callback, time_step))
        return "loop_handle"


class FakeEntityGizmo:
    """Entity-Gizmo stub with external-target registration."""

    def __init__(self) -> None:
        self.active = True
        self.external_targets: list[tuple[int, object, object, object]] = []

    def register_external_target(
        self,
        target_id: int,
        target_type: object,
        target: object,
        actor_type: object,
    ) -> object:
        self.external_targets.append((target_id, target_type, target, actor_type))
        return dexsim.interaction.EntityGizmoResult.SUCCESS


class FakeWorld:
    """World stub exposing the render-thread loop API."""

    def __init__(self) -> None:
        self.thread_runtime = FakeThreadRuntime()
        self.physics_updates: list[float] = []
        self.entity_gizmo: object | None = None
        self.entity_gizmo_configs: list[object | None] = []
        self.window = SimpleNamespace(add_input_control=lambda control: None)
        self.window_open_count = 0
        self.window_closed = False

    def thread_rt(self) -> FakeThreadRuntime:
        return self.thread_runtime

    def update(self, physics_dt: float) -> None:
        self.physics_updates.append(physics_dt)

    def _flush_render_updates(self) -> int:
        return 0

    def enable_entity_gizmo(self, config: object | None = None) -> object:
        self.entity_gizmo_configs.append(config)
        if self.entity_gizmo is None:
            self.entity_gizmo = FakeEntityGizmo()
        self.entity_gizmo.active = True
        return self.entity_gizmo

    def disable_entity_gizmo(self) -> None:
        if self.entity_gizmo is not None:
            self.entity_gizmo.active = False

    def get_entity_gizmo(self) -> object | None:
        if self.entity_gizmo is not None and self.entity_gizmo.active:
            return self.entity_gizmo
        return None

    def open_window(self) -> None:
        self.window_open_count += 1
        self.window_closed = False

    def get_windows(self) -> object:
        return self.window

    def close_window(self) -> None:
        self.window_closed = True


class FakeEnv:
    """Environment stub that creates fake cameras and point clouds."""

    def __init__(self) -> None:
        self.created_cameras: list[FakeCamera] = []
        self.created_point_clouds: list[FakePointCloud] = []

    def create_camera(self, name: str, width: int, height: int) -> FakeCamera:
        camera = FakeCamera()
        self.created_cameras.append(camera)
        return camera

    def create_point_cloud(self, name: str) -> FakePointCloud:
        point_cloud = FakePointCloud(name)
        self.created_point_clouds.append(point_cloud)
        return point_cloud


class FakeVisualizationRuntime:
    """Visualization runtime stub for lifecycle unit tests."""

    def __init__(self) -> None:
        self.is_running = True
        self.capture_calls: list[dict[str, object]] = []
        self.refresh_count = 0
        self.stopped = False

    def capture(self, **kwargs: object) -> bool:
        before_capture = kwargs.pop("before_capture", None)
        if before_capture is not None:
            before_capture()
        self.capture_calls.append(kwargs)
        return True

    def refresh_scene(self) -> SimpleNamespace:
        self.refresh_count += 1
        return SimpleNamespace(scene_revision=self.refresh_count)

    def stop(self) -> None:
        self.is_running = False
        self.stopped = True


class FakeInteractiveGizmo:
    """Minimal shared target controller for browser-command routing tests."""

    def __init__(self) -> None:
        self.owner: str | None = None
        self.requested_poses: list[torch.Tensor] = []

    def begin_interaction(self, source_id: str) -> bool:
        if self.owner not in {None, source_id}:
            return False
        self.owner = source_id
        return True

    def request_local_pose(self, pose: torch.Tensor, *, source_id: str) -> bool:
        if self.owner not in {None, source_id}:
            return False
        self.requested_poses.append(pose.clone())
        return True

    def end_interaction(self, source_id: str) -> bool:
        if self.owner != source_id:
            return False
        self.owner = None
        return True


def _make_sim_manager(
    window: object | None = None, *, enable_entity_gizmo: bool = True
) -> SimulationManager:
    """Create a minimally initialized simulation manager for recorder tests."""
    sim = object.__new__(SimulationManager)
    sim.instance_id = 0
    sim.sim_config = SimpleNamespace(
        width=64,
        height=48,
        enable_entity_gizmo=enable_entity_gizmo,
        visualization=SimpleNamespace(backend="none"),
    )
    sim._window = window
    sim._auto_entity_gizmo_pending = enable_entity_gizmo
    sim._window_record_state = None
    sim._window_record_camera = None
    sim._window_record_save_threads = []
    sim._window_record_hotkey_cfg = None
    sim._window_record_input_control = None
    sim._window_capture_requests = queue.SimpleQueue()
    sim._window_camera_pose_hotkey_cfg = None
    sim._window_camera_pose_input_control = None
    sim._env = FakeEnv()
    sim._world = FakeWorld()
    sim.physics = DefaultPhysicsBackend(sim)
    sim._pending_record_dt = 0.0
    sim._native_default_plane = object()
    sim._default_plane = SimpleNamespace(native=lambda: sim._native_default_plane)
    sim._visualization_runtime = None
    sim.is_window_opened = window is not None
    return sim


def _make_visualization_sim_manager() -> (
    tuple[SimulationManager, FakeVisualizationRuntime]
):
    """Create a manager with a running fake Viser runtime."""
    sim = object.__new__(SimulationManager)
    runtime = FakeVisualizationRuntime()
    sim.sim_config = SimpleNamespace(
        physics_dt=0.01,
        physics_cfg=DefaultPhysicsCfg(),
        visualization=SimpleNamespace(backend="viser"),
        render_cfg=SimpleNamespace(renderer="hybrid"),
    )
    sim.device = SimpleNamespace(type="cpu")
    sim.profiler = Profiler(None, torch.device("cpu"))
    sim._is_initialized_gpu_physics = False
    sim._world = FakeWorld()
    sim.physics = DefaultPhysicsBackend(sim)
    sim._pending_record_dt = 0.0
    sim.is_window_opened = False
    sim.prepare = MagicMock()
    sim.sync_render_state = MagicMock()
    sim._window_record_state = None
    sim._visualization_runtime = runtime
    sim._visualization_overlays = None
    sim._visualization_topology_revision = 2
    sim._visualization_manifest_topology_revision = 1
    sim._visualization_sim_step = 0
    sim._visualization_sim_time = 0.0
    sim._visualization_error_reported = False
    return sim, runtime


def _make_runtime_control_sim_manager(
    *,
    num_envs: int = 2,
    backend: str = "newton",
) -> tuple[SimulationManager, MagicMock]:
    """Create a manager stub at the pre-prepare runtime-control boundary."""
    sim = object.__new__(SimulationManager)
    sim.sim_config = SimpleNamespace(num_envs=num_envs)
    sim.physics = SimpleNamespace(name=backend)
    sim._robots = {"robot": object()}
    sim._articulations = {}
    sim._rigid_objects = {"table": object()}
    sim._fluid_objects = {}
    sim._deformable_objects = {
        "cloth": SimpleNamespace(
            cfg=SurfaceDeformableObjectCfg(uid="cloth", particle_flags=[0, 1, 0])
        )
    }
    spawn_scene = MagicMock()
    spawn_scene.arena_names = tuple(f"arena_{index}" for index in range(num_envs))
    spawn_scene.builder.is_finalized = False
    sim._spawn_scene = spawn_scene
    return sim, spawn_scene.builder


@pytest.fixture
def isolated_managers(monkeypatch: pytest.MonkeyPatch) -> list[MagicMock]:
    """Use real manager ownership and teardown with independent native doubles."""
    worlds: list[MagicMock] = []

    def create_world(config: object) -> MagicMock:
        world = MagicMock()
        worlds.append(world)
        return world

    monkeypatch.setenv("EMBODICHAIN_SIM_EXIT_PROCESS", "1")
    monkeypatch.setattr(
        sim_manager_module.os,
        "_exit",
        lambda code: pytest.fail(f"Unexpected process exit {code}"),
    )
    monkeypatch.setattr(SimulationManager, "_instances", {})
    monkeypatch.setattr(
        SimulationManager, "_cleanup_queue", sim_manager_module._CleanupQueue()
    )
    monkeypatch.setattr(SimulationManager, "_initialized_process_renderer", False)
    monkeypatch.setattr(
        SimulationManager,
        "_convert_sim_config",
        lambda *_: SimpleNamespace(renderer=dexsim.types.Renderer.NORENDER),
    )
    monkeypatch.setattr(sim_manager_module, "_initialize_warp_runtime", lambda *_: None)
    monkeypatch.setattr(
        sim_manager_module, "make_physics_backend", lambda *_: MagicMock()
    )
    monkeypatch.setattr(
        sim_manager_module, "SpawnScene", lambda *args, **kwargs: MagicMock()
    )
    monkeypatch.setattr(sim_manager_module.dexsim, "World", create_world)
    monkeypatch.setattr(SimulationManager, "enable_physics", lambda *_: None)
    monkeypatch.setattr(
        SimulationManager, "_declare_spawn_default_plane", lambda *_: None
    )
    monkeypatch.setattr(SimulationManager, "wait_scene_destruction", MagicMock())
    return worlds


def test_close_is_scoped_to_owner_and_safe_after_id_reuse(isolated_managers):
    cfg = SimulationManagerCfg(
        startup_summary="off", headless=True, render_cfg=RenderCfg(renderer="no-render")
    )
    queued = SimulationManager(cfg)
    queued.destroy(exit_process=False)
    queued.destroy(exit_process=False)
    with SimulationManager(cfg) as first:
        with SimulationManager(cfg) as second:
            assert SimulationManager.get_instance(first.instance_id) is first
            # Legacy Gym owners call destroy() during __exit__.
            second.destroy()
            assert SimulationManager._cleanup_queue.qsize() == 1
        isolated_managers[2].quit.assert_called_once_with()
        isolated_managers[1].quit.assert_not_called()
        with SimulationManager(cfg) as replacement:
            assert replacement.instance_id == second.instance_id
            second.close()
            second.destroy()
            assert SimulationManager.get_instance(second.instance_id) is replacement
        with pytest.raises(RuntimeError, match="closed"):
            second.update()
    isolated_managers[0].quit.assert_not_called()
    SimulationManager.wait_scene_destruction.assert_not_called()
    assert SimulationManager._cleanup_queue.qsize() == 1
    queued.close()
    assert SimulationManager._cleanup_queue.empty()
    SimulationManager.flush_cleanup_queue()
    SimulationManager.wait_scene_destruction.assert_called_once()
    for world in isolated_managers:
        world.quit.assert_called_once_with()
    assert SimulationManager.get_instance_num() == 0


@pytest.mark.parametrize("stage", ["config", "world", "scene"])
def test_constructor_rolls_back_before_returning_to_caller(
    isolated_managers, monkeypatch, stage
):
    cfg = SimulationManagerCfg(
        startup_summary="off", headless=True, render_cfg=RenderCfg(renderer="no-render")
    )
    failure = ValueError("initialization failed")

    def fail(*args):
        raise failure

    with SimulationManager(cfg) as live:
        if stage == "world":
            monkeypatch.setattr(sim_manager_module.dexsim, "World", fail)
        else:
            hook = (
                "_convert_sim_config"
                if stage == "config"
                else "_declare_spawn_default_plane"
            )
            monkeypatch.setattr(SimulationManager, hook, fail)
        with pytest.raises(ValueError) as caught:
            with SimulationManager(cfg):
                pytest.fail("A failed constructor cannot enter the context")
        assert caught.value is failure
        assert SimulationManager._cleanup_queue.empty()
        assert SimulationManager.get_instance_num() == 1
        assert SimulationManager.get_instance(live.instance_id) is live
        isolated_managers[0].quit.assert_not_called()
        if stage == "scene":
            isolated_managers[1].quit.assert_called_once_with()


@pytest.mark.parametrize(
    "failure", [RuntimeError("failed"), KeyboardInterrupt(), SystemExit(17)]
)
def test_exceptional_exit_releases_chained_views_and_preserves_failure(
    isolated_managers, failure
):
    refs = []

    class View:
        pass

    def use_view():
        view = View()
        refs.append(weakref.ref(view))
        raise ValueError("native operation")

    def step():
        try:
            use_view()
        except ValueError as cause:
            raise failure from cause

    def check_release() -> None:
        assert refs[0]() is None

    with pytest.raises(type(failure)) as caught:
        with SimulationManager(
            SimulationManagerCfg(
                startup_summary="off",
                headless=True,
                render_cfg=RenderCfg(renderer="no-render"),
            )
        ):
            isolated_managers[0].quit.side_effect = check_release
            step()
    assert caught.value is failure
    assert isinstance(failure.__cause__, ValueError)
    assert not getattr(failure, "__notes__", ())
    assert any(entry.name == "step" for entry in caught.traceback)
    isolated_managers[0].quit.assert_called_once_with()
    assert SimulationManager.get_instance_num() == 0


def test_cleanup_failure_is_reported_once_without_replacing_body_error(
    isolated_managers,
):
    with pytest.raises(ValueError, match="body") as caught:
        with SimulationManager(
            SimulationManagerCfg(
                startup_summary="off",
                headless=True,
                render_cfg=RenderCfg(renderer="no-render"),
            )
        ) as sim:
            isolated_managers[0].quit.side_effect = RuntimeError("quit failed")
            raise ValueError("body")
    assert "quit failed" in caught.value.__notes__[0]
    with pytest.raises(RuntimeError, match="quit failed"):
        sim.close()
    isolated_managers[0].quit.assert_called_once_with()
    assert SimulationManager.get_instance_num() == 0


def test_failed_deferred_owner_does_not_strand_the_next_manager(isolated_managers):
    cfg = SimulationManagerCfg(
        startup_summary="off", headless=True, render_cfg=RenderCfg(renderer="no-render")
    )
    first, second = SimulationManager(cfg), SimulationManager(cfg)
    first.stop_visualization = MagicMock(side_effect=RuntimeError("viewer failed"))
    first.destroy(exit_process=False)
    second.destroy(exit_process=False)
    with pytest.raises(RuntimeError, match="viewer failed"):
        SimulationManager.flush_cleanup_queue()
    for world in isolated_managers:
        world.quit.assert_called_once_with()
    assert SimulationManager.get_instance_num() == 0


def test_scene_timeout_is_observable_for_synchronous_owners(monkeypatch):
    monkeypatch.setattr(dexsim, "get_world_num", lambda: 1)
    with pytest.raises(TimeoutError, match="still alive"):
        SimulationManager.wait_scene_destruction(timeout_ms=0, raise_on_timeout=True)


def test_flush_cleanup_queue_returns_immediately_when_no_destroy_is_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleanup_queue: queue.Queue = queue.Queue()
    collect = MagicMock()
    wait_scene_destruction = MagicMock()
    monkeypatch.setattr(SimulationManager, "_cleanup_queue", cleanup_queue)
    monkeypatch.setattr(gc, "collect", collect)
    monkeypatch.setattr(
        SimulationManager, "wait_scene_destruction", wait_scene_destruction
    )

    SimulationManager.flush_cleanup_queue()

    collect.assert_not_called()
    wait_scene_destruction.assert_not_called()


def test_flush_cleanup_queue_waits_after_running_pending_destroy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleanup_queue: queue.Queue = queue.Queue()
    destroy = MagicMock()
    cleanup_queue.put(destroy)
    collect = MagicMock()
    wait_scene_destruction = MagicMock()
    monkeypatch.setattr(SimulationManager, "_cleanup_queue", cleanup_queue)
    monkeypatch.setattr(SimulationManager, "_instances", {})
    monkeypatch.setattr(gc, "collect", collect)
    monkeypatch.setattr(
        SimulationManager, "wait_scene_destruction", wait_scene_destruction
    )

    SimulationManager.flush_cleanup_queue()

    destroy.assert_called_once_with()
    collect.assert_called_once_with()
    wait_scene_destruction.assert_called_once_with()


@pytest.mark.parametrize("worlds", [0, 1])
def test_wait_scene_destruction_collects_only_when_worlds_remain(
    monkeypatch: pytest.MonkeyPatch, worlds: int
) -> None:
    """An empty World set needs no GC; cyclic live Worlds still get collected."""
    counts = iter([worlds, 0])
    monkeypatch.setattr(dexsim, "get_world_num", lambda: next(counts))
    collect = MagicMock()
    monkeypatch.setattr(gc, "collect", collect)
    SimulationManager.wait_scene_destruction()
    assert collect.call_count == worlds


def test_flush_cleanup_queue_preserves_other_live_managers(monkeypatch):
    cleanup_queue = queue.Queue()
    cleanup_queue.put(MagicMock())
    wait = MagicMock()
    monkeypatch.setattr(SimulationManager, "_cleanup_queue", cleanup_queue)
    monkeypatch.setattr(SimulationManager, "_instances", {1: object()})
    monkeypatch.setattr(SimulationManager, "wait_scene_destruction", wait)
    SimulationManager.flush_cleanup_queue()
    wait.assert_not_called()


@pytest.mark.parametrize("owns_registry_entry", [False, True])
def test_deferred_destroy_prepares_backend_before_releasing_world(
    monkeypatch: pytest.MonkeyPatch,
    owns_registry_entry: bool,
) -> None:
    """Backend-owned views are released before Spawn and World resources."""
    events: list[str] = []

    class CyclicView:
        def __init__(self) -> None:
            self.retained_view = self

    sim = object.__new__(SimulationManager)
    spawn_scene = MagicMock()
    spawn_scene.close.side_effect = lambda: events.append("spawn_close")
    sim.physics = SimpleNamespace(
        prepare_for_teardown=lambda: events.append("backend_prepare")
    )
    sim._gizmos = {}
    sim._markers = {}
    view = CyclicView()
    released = weakref.finalize(view, events.append, "view_released")
    sim._rigid_objects = {
        "asset": SimpleNamespace(
            _data=view, _entities=[view], _spawn_result=spawn_scene
        )
    }
    del view
    sim._constraints = {}
    sim._rigid_object_groups = {}
    sim._fluid_objects = {}
    sim._deformable_objects = {}
    sim._articulations = {}
    sim._robots = {}
    sim._sensors = {}
    sim._lights = {}
    sim._visual_materials = {}
    sim._texture_cache = {}
    sim._arenas = []
    sim._spawn_scene = spawn_scene
    sim._default_plane = object()
    sim._sensors = {}
    sim._env = SimpleNamespace(clean=lambda: events.append("env_clean"))
    sim._world = SimpleNamespace(quit=lambda: events.append("world_quit"))
    sim.instance_id = 0
    sim.is_window_recording = lambda: False
    sim.wait_window_record_saves = lambda: events.append("record_wait")
    sim.clean_materials = lambda: events.append("material_clean")
    sim.is_window_opened = False

    replacement = SimpleNamespace(_world=MagicMock())
    instances = {0: sim if owns_registry_entry else replacement}
    monkeypatch.setattr(SimulationManager, "_instances", instances)

    def reset(instance_id):
        events.append("manager_reset")
        instances.pop(instance_id)

    monkeypatch.setattr(SimulationManager, "reset", reset)
    collect = gc.collect

    def collect_views() -> int:
        events.append("gc_collect")
        return collect()

    monkeypatch.setattr(gc, "collect", collect_views)

    sim._deferred_destroy()

    # Clearing a facade can make its cyclic native views collectible. Their
    # finalizers must run before the owning native Scene/World are closed.
    assert not released.alive
    assert events.index("backend_prepare") < events.index("view_released")
    assert events.index("view_released") < events.index("spawn_close")
    assert events.index("backend_prepare") < events.index("gc_collect")
    assert events.index("backend_prepare") < events.index("spawn_close")
    assert events.index("backend_prepare") < events.index("world_quit")
    assert instances == ({} if owns_registry_entry else {0: replacement})
    assert events.count("manager_reset") == int(owns_registry_entry)
    replacement._world.quit.assert_not_called()


def test_sim_update_refreshes_dirty_visualization_and_captures_current_state() -> None:
    sim, runtime = _make_visualization_sim_manager()

    sim.update(step=2)

    assert runtime.refresh_count == 1
    assert sim._visualization_manifest_topology_revision == 2
    assert [call["sim_step"] for call in runtime.capture_calls] == [1, 2]
    assert [call["sim_time"] for call in runtime.capture_calls] == [0.01, 0.02]
    assert [call["capture_camera_images"] for call in runtime.capture_calls] == [
        False,
        True,
    ]
    assert all(call["overlays"] is None for call in runtime.capture_calls)
    assert sim.sync_render_state.call_count == 2


@pytest.mark.parametrize("step", [0, 1, 3])
def test_sim_update_owns_physics_and_visualization_time(step: int) -> None:
    sim, runtime = _make_visualization_sim_manager()
    physics_dt = 0.02
    events: list[str] = []
    sim.update_gizmos = lambda: events.append("control")
    world_update = sim._world.update
    capture = runtime.capture

    def update_world(dt: float) -> None:
        events.append("physics")
        world_update(dt)

    def capture_state(**kwargs: object) -> bool:
        events.append("capture")
        return capture(**kwargs)

    sim._world.update = update_world
    runtime.capture = capture_state

    sim.update(physics_dt=physics_dt, step=step)

    assert events == ["control", "physics", "capture"] * step
    assert sim._world.physics_updates == [physics_dt] * step
    assert sim._visualization_sim_step == step
    assert sim.physics_step_index == step
    assert sim._visualization_sim_time == pytest.approx(step * physics_dt)
    assert sim.simulation_time == pytest.approx(step * physics_dt)


def test_drawing_markers_and_publishing_visualization_do_not_step_physics() -> None:
    sim, runtime = _make_visualization_sim_manager()
    sim._markers = {}
    sim._env = MagicMock()
    cfg = MarkerCfg(name="target", marker_type="axis", axis_xpos=np.eye(4))

    handles = sim.draw_marker(cfg)
    sim.capture_visualization(force=True)

    assert handles == [sim._env.create_axis.return_value]
    assert sim._world.physics_updates == []
    assert sim._visualization_sim_step == 0
    assert sim._visualization_sim_time == 0.0
    assert sim.simulation_time == 0.0
    assert runtime.capture_calls[-1]["sim_step"] == 0
    assert runtime.capture_calls[-1]["sim_time"] == 0.0


@pytest.mark.no_sim
def test_axis_helper_publishes_without_advancing_simulation() -> None:
    from embodichain.lab.sim.utility.atom_action_utils import draw_axis

    sim, runtime = _make_visualization_sim_manager()
    sim._markers = {}
    sim._env = MagicMock()

    draw_axis(SimpleNamespace(sim=sim), torch.eye(4))

    assert sim._world.physics_updates == []
    assert sim._visualization_sim_step == 0
    assert sim._visualization_sim_time == 0.0
    assert runtime.capture_calls[-1]["sim_time"] == 0.0


@pytest.mark.no_sim
def test_camera_keyboard_edits_capture_viser_snapshots_without_physics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from embodichain.lab.sim.utility import keyboard_utils

    sim, runtime = _make_visualization_sim_manager()
    sim._markers = {}
    sim._env = MagicMock()
    pose = torch.eye(4).unsqueeze(0)
    snapshots: list[torch.Tensor] = []
    original_capture = runtime.capture

    def set_pose(value: torch.Tensor) -> None:
        pose.copy_(value)

    def capture(**kwargs: object) -> bool:
        assert kwargs["force"] is True
        snapshots.append(pose.clone())
        return original_capture(**kwargs)

    runtime.capture = capture
    sensor = SimpleNamespace(
        num_instances=1,
        is_attached=False,
        _entities=[MagicMock()],
        get_local_pose=lambda **_: pose.clone(),
        get_arena_pose=lambda **_: pose.clone(),
        set_local_pose=set_pose,
        update=MagicMock(),
        get_data=lambda: {"color": torch.zeros((1, 2, 2, 3), dtype=torch.uint8)},
    )
    monkeypatch.setattr(SimulationManager, "get_instance", lambda: sim)
    keys = iter([ord("w"), ord("d"), 255, 27])
    monkeypatch.setattr(keyboard_utils.cv2, "waitKey", lambda _: next(keys))
    monkeypatch.setattr(keyboard_utils.cv2, "imshow", lambda *_: None)
    monkeypatch.setattr(keyboard_utils.cv2, "destroyAllWindows", lambda: None)

    keyboard_utils.run_keyboard_control_for_camera(sensor, vis_pose=True)

    assert len(snapshots) == 2
    assert snapshots[0][0, 2, 3] == pytest.approx(0.01)
    assert snapshots[0][0, 1, 3] == 0.0
    assert snapshots[1][0, 2, 3] == pytest.approx(0.01)
    assert snapshots[1][0, 1, 3] == pytest.approx(0.01)
    assert len(runtime.capture_calls) == 2
    assert sim._world.physics_updates == []
    assert sim._visualization_sim_step == 0
    assert sim._visualization_sim_time == 0.0


@pytest.mark.no_sim
def test_default_state_publication_does_not_integrate_time() -> None:
    state = SimpleNamespace(time=0.0, position=1.0, published=False)

    def update(dt: float) -> None:
        state.time += dt
        state.position += 2.0 * dt
        state.published = True

    backend = DefaultPhysicsBackend(
        SimpleNamespace(_world=SimpleNamespace(update=update))
    )
    backend.sync_render_state(object())

    assert state.published
    assert state.time == 0.0
    assert state.position == 1.0


def test_sim_manager_persists_overlays_across_automatic_captures() -> None:
    sim, runtime = _make_visualization_sim_manager()
    overlays = SceneOverlays(
        point_clouds=(
            PointCloudOverlay(
                "workspace",
                np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
            ),
        )
    )

    sim.set_visualization_overlays(overlays)
    sim.update(step=1)

    assert sim.visualization_overlays is overlays
    assert runtime.capture_calls[-1]["overlays"] is overlays

    sim.set_visualization_overlays(None)
    assert sim.visualization_overlays is None
    assert runtime.capture_calls[-1]["overlays"] is None


def test_sim_manager_visualizes_native_point_cloud() -> None:
    sim = _make_sim_manager()
    points = torch.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
    colors = torch.tensor([[255, 0, 0, 1], [0, 255, 0, 0]])

    point_cloud = sim.visualize_point_cloud(
        points,
        colors=colors,
        point_size=3.0,
        name="workspace",
    )

    assert point_cloud is sim._env.created_point_clouds[0]
    assert point_cloud.name == "workspace"
    assert point_cloud.point_size == 3.0
    np.testing.assert_array_equal(point_cloud.points, points.numpy())
    np.testing.assert_allclose(
        point_cloud.colors,
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
    )

    default_color_cloud = sim.visualize_point_cloud(points, name="default_colors")
    np.testing.assert_array_equal(
        default_color_cloud.colors,
        np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
    )


def test_sim_manager_routes_viser_gizmo_commands_in_local_arena_frame() -> None:
    sim = object.__new__(SimulationManager)
    gizmo = FakeInteractiveGizmo()
    commands = tuple(
        GizmoCommand(
            run_id="run",
            scene_revision=2,
            sequence=sequence,
            gizmo_id="cube",
            phase=phase,
            client_id="client-a",
            position=np.array([2.0 + sequence, 0.0, 0.5], dtype=np.float32),
            wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        )
        for sequence, phase in enumerate(("start", "update", "end"), start=1)
    )
    sim.sim_config = SimpleNamespace(
        visualization=SimpleNamespace(allow_commands=True),
    )
    sim.device = torch.device("cpu")
    sim._gizmos = {"cube": gizmo}
    sim.__dict__["arena_offsets"] = torch.tensor([[2.0, 0.0, 0.0]])
    sim._visualization_runtime = SimpleNamespace(
        exporter=SimpleNamespace(run_id="run", scene_revision=2),
        drain_gizmo_commands=lambda: commands,
    )

    accepted = sim.process_visualization_commands()

    assert accepted == 3
    assert gizmo.owner is None
    np.testing.assert_allclose(
        gizmo.requested_poses[-1][0, :3, 3],
        [3.0, 0.0, 0.5],
    )


def _make_pick_sim_manager(pick_commands, resolve):
    """Build a minimally initialized manager with stubbed gizmo lifecycle."""
    sim = object.__new__(SimulationManager)
    sim._gizmos = {}
    sim._picker_gizmo = None
    enabled: list = []
    disabled: list = []

    def fake_enable(uid, control_part=None, gizmo_cfg=None):
        enabled.append((uid, control_part))
        gizmo = SimpleNamespace(control_part=control_part)
        gizmo_key = f"{uid}:{control_part}" if control_part else uid
        sim._gizmos[gizmo_key] = gizmo
        return gizmo

    def fake_disable(uid, control_part=None):
        disabled.append((uid, control_part))
        gizmo_key = f"{uid}:{control_part}" if control_part else uid
        sim._gizmos.pop(gizmo_key, None)

    sim.enable_gizmo = fake_enable
    sim.disable_gizmo = fake_disable
    sim.has_gizmo = (
        lambda uid, control_part=None: (
            f"{uid}:{control_part}" if control_part else uid
        )
        in sim._gizmos
    )
    sim.sim_config = SimpleNamespace(
        visualization=SimpleNamespace(allow_commands=True),
    )
    sim._visualization_runtime = SimpleNamespace(
        exporter=SimpleNamespace(
            run_id="run",
            scene_revision=2,
            resolve_node_target=resolve,
        ),
        drain_pick_commands=lambda: pick_commands,
    )
    return sim, enabled, disabled


def test_process_pick_commands_attaches_single_picker_gizmo() -> None:
    pick_commands = (
        PickCommand(
            run_id="run",
            scene_revision=2,
            client_id="client-a",
            node_id="env:0/rigid:cube",
        ),
        PickCommand(
            run_id="run",
            scene_revision=2,
            client_id="client-a",
            node_id="env:0/robot:ur10",
        ),
        PickCommand(
            run_id="run",
            scene_revision=2,
            client_id="client-a",
            node_id=None,
        ),
    )

    def resolve(node_id: str):
        if node_id == "env:0/rigid:cube":
            return ("cube", "rigid")
        if node_id == "env:0/robot:ur10":
            return ("ur10", "robot")
        return None

    sim, enabled, disabled = _make_pick_sim_manager(pick_commands, resolve)

    processed = sim.process_pick_commands()

    assert processed == 3
    # cube attached, then swapped to ur10 (disabling cube), then ur10 cleared.
    assert enabled == [("cube", None), ("ur10", None)]
    assert disabled == [("cube", None), ("ur10", None)]
    assert sim._picker_gizmo is None


def test_process_pick_commands_skips_non_gizmo_targets() -> None:
    pick_commands = (
        PickCommand(
            run_id="run",
            scene_revision=2,
            client_id="client-a",
            node_id="env:0/soft:cloth",
        ),
    )
    sim, enabled, disabled = _make_pick_sim_manager(
        pick_commands, lambda node_id: ("cloth", "soft")
    )

    processed = sim.process_pick_commands()

    assert processed == 1
    assert enabled == []  # soft bodies are not gizmo-able
    assert disabled == []
    assert sim._picker_gizmo is None


def test_process_pick_commands_is_noop_for_already_picked_target() -> None:
    pick_commands = (
        PickCommand(
            run_id="run",
            scene_revision=2,
            client_id="client-a",
            node_id="env:0/rigid:cube",
        ),
        PickCommand(
            run_id="run",
            scene_revision=2,
            client_id="client-a",
            node_id="env:0/rigid:cube",  # same target again
        ),
    )
    sim, enabled, disabled = _make_pick_sim_manager(
        pick_commands, lambda node_id: ("cube", "rigid")
    )

    processed = sim.process_pick_commands()

    assert processed == 2
    # The second pick is a no-op: no flicker from disable+re-enable.
    assert enabled == [("cube", None)]
    assert disabled == []
    assert sim._picker_gizmo == ("cube", None)


@pytest.mark.parametrize(
    ("node_id", "target", "gizmo_key"),
    [
        ("env:0/rigid:cube", ("cube", "rigid"), "cube"),
        ("env:0/robot:ur10", ("ur10", "robot"), "ur10:arm"),
    ],
)
def test_process_pick_commands_preserves_user_created_gizmo(
    node_id: str,
    target: tuple[str, str],
    gizmo_key: str,
) -> None:
    pick_commands = (
        PickCommand(
            run_id="run",
            scene_revision=2,
            client_id="client-a",
            node_id=node_id,
        ),
        PickCommand(
            run_id="run",
            scene_revision=2,
            client_id="client-a",
            node_id=None,
        ),
    )
    sim, enabled, disabled = _make_pick_sim_manager(
        pick_commands,
        lambda node_id: target,
    )
    user_gizmo = SimpleNamespace(control_part=None)
    sim._gizmos[gizmo_key] = user_gizmo

    processed = sim.process_pick_commands()

    assert processed == 2
    assert enabled == []
    assert disabled == []
    assert sim._gizmos[gizmo_key] is user_gizmo
    assert sim._picker_gizmo is None


def test_process_pick_commands_ignores_stale_scene_revision() -> None:
    pick_commands = (
        PickCommand(
            run_id="run",
            scene_revision=99,  # stale
            client_id="client-a",
            node_id="env:0/rigid:cube",
        ),
    )
    sim, enabled, disabled = _make_pick_sim_manager(
        pick_commands, lambda node_id: ("cube", "rigid")
    )

    processed = sim.process_pick_commands()

    assert processed == 1
    assert enabled == []
    assert sim._picker_gizmo is None


def test_process_pick_commands_noop_without_command_permission() -> None:
    sim = object.__new__(SimulationManager)
    sim.sim_config = SimpleNamespace(
        visualization=SimpleNamespace(allow_commands=False),
    )
    sim._visualization_runtime = SimpleNamespace(
        exporter=SimpleNamespace(run_id="run", scene_revision=2),
        drain_pick_commands=lambda: (
            PickCommand(
                run_id="run",
                scene_revision=2,
                client_id="client-a",
                node_id="env:0/rigid:cube",
            ),
        ),
    )

    assert sim.process_pick_commands() == 0


def test_simulation_config_nests_viser_server_under_visualization() -> None:
    cfg = SimulationManagerCfg()

    assert cfg.visualization.viser_server.port == 8080
    assert not hasattr(cfg, "viser_server")


def test_simulation_config_forces_headless_mode_for_viser() -> None:
    cfg = SimulationManagerCfg(
        headless=False,
        visualization=VisualizationCfg(backend="viser"),
    )

    assert cfg.headless


def test_headless_simulation_does_not_enable_viser() -> None:
    cfg = SimulationManagerCfg(headless=True)

    assert cfg.visualization.backend == "none"


@pytest.mark.parametrize(
    ("backend", "runtime_active", "expected"),
    [
        ("none", False, True),
        ("none", True, False),
        ("viser", False, False),
    ],
)
def test_native_window_availability_depends_on_visualization_backend(
    backend: str,
    runtime_active: bool,
    expected: bool,
) -> None:
    sim = object.__new__(SimulationManager)
    sim.sim_config = SimpleNamespace(
        visualization=SimpleNamespace(backend=backend),
    )
    sim._visualization_runtime = object() if runtime_active else None

    assert sim.can_open_native_window() is expected


def test_open_window_skips_viser_backend() -> None:
    sim = object.__new__(SimulationManager)
    sim.sim_config = SimpleNamespace(
        visualization=SimpleNamespace(backend="viser"),
    )
    sim._visualization_runtime = None
    sim._world = MagicMock()

    opened = sim.open_window()

    assert not opened
    sim._world.open_window.assert_not_called()


def test_open_window_allows_native_backend() -> None:
    sim = object.__new__(SimulationManager)
    sim.sim_config = SimpleNamespace(
        visualization=SimpleNamespace(backend="none"),
    )
    sim._visualization_runtime = None
    sim._world = MagicMock()
    sim._window_record_hotkey_cfg = None
    sim._window_record_input_control = None
    sim._window_camera_pose_hotkey_cfg = None
    sim._window_camera_pose_input_control = None
    sim._auto_entity_gizmo_pending = True
    sim.is_window_opened = False

    opened = sim.open_window()

    assert opened
    sim._world.open_window.assert_called_once_with()
    assert sim.is_window_opened


def test_open_window_is_idempotent() -> None:
    sim = object.__new__(SimulationManager)
    sim.sim_config = SimpleNamespace(
        visualization=SimpleNamespace(backend="none"),
    )
    sim._visualization_runtime = None
    sim._world = MagicMock()
    sim.is_window_opened = True

    opened = sim.open_window()

    assert opened
    sim._world.open_window.assert_not_called()


def test_open_window_registers_capture_hotkey_for_existing_window() -> None:
    sim = _make_sim_manager(window=FakeWindow(np.ones((2, 2, 3), dtype=np.uint8)))
    sim._window_capture_hotkey_cfg = {
        "save_path": None,
        "image_prefix": "capture",
        "hotkey": "c",
    }
    sim._window_capture_input_control = None

    assert sim.open_window()

    assert len(sim._window.input_controls) == 1


def test_entity_gizmo_delegates_to_dexsim_and_excludes_default_plane() -> None:
    sim = _make_sim_manager()
    config = object()

    controller = sim.enable_entity_gizmo(config)

    assert controller is sim._world.entity_gizmo
    assert sim._world.entity_gizmo_configs == [config]
    assert controller.external_targets == [
        (
            SimulationManager._DEFAULT_PLANE_GIZMO_TARGET_ID,
            dexsim.interaction.EntityGizmoTargetType.RIGID_BODY,
            sim._native_default_plane,
            dexsim.types.ActorType.STATIC,
        )
    ]


def test_open_window_enables_entity_gizmo_by_default() -> None:
    sim = _make_sim_manager()

    assert sim.open_window()

    assert sim.is_window_opened is True
    assert sim._world.window_open_count == 1
    assert sim._world.entity_gizmo_configs == [None]
    assert (
        sim._world.get_entity_gizmo().external_targets[0][2]
        is sim._native_default_plane
    )


def test_entity_gizmo_can_be_disabled_in_startup_configuration() -> None:
    cfg = SimulationManagerCfg()
    assert cfg.enable_entity_gizmo is True
    cfg = SimulationManagerCfg(enable_entity_gizmo=False)
    sim = _make_sim_manager(enable_entity_gizmo=cfg.enable_entity_gizmo)

    assert sim.open_window()
    sim.close_window()
    assert sim.open_window()
    assert sim._world.get_entity_gizmo() is None
    assert sim._world.entity_gizmo_configs == []


@pytest.mark.parametrize("before_first_window", [True, False])
def test_explicit_entity_gizmo_disable_survives_window_reopen(
    before_first_window: bool,
) -> None:
    sim = _make_sim_manager()
    if not before_first_window:
        assert sim.open_window()
    sim.disable_entity_gizmo()
    sim.close_window()
    assert sim.open_window()
    assert sim._world.get_entity_gizmo() is None
    assert len(sim._world.entity_gizmo_configs) == (0 if before_first_window else 1)

    controller = sim.enable_entity_gizmo()
    sim.close_window()
    assert sim.open_window()
    assert sim._world.get_entity_gizmo() is controller


def test_native_entity_gizmo_disable_is_not_overridden_on_reopen() -> None:
    sim = _make_sim_manager()
    assert sim.open_window()
    sim._world.disable_entity_gizmo()
    sim.close_window()
    assert sim.open_window()
    assert sim._world.get_entity_gizmo() is None
    assert sim._world.entity_gizmo_configs == [None]


def test_window_reopen_preserves_explicit_entity_gizmo_configuration() -> None:
    sim = _make_sim_manager()
    config = object()
    controller = sim.enable_entity_gizmo(config)
    assert sim.open_window()
    sim.close_window()
    assert sim.open_window()
    assert sim._world.get_entity_gizmo() is controller
    assert sim._world.entity_gizmo_configs == [config]


def test_failed_window_open_does_not_consume_gizmo_startup_default() -> None:
    sim = _make_sim_manager()
    window = sim._world.window
    sim._world.window = None
    assert not sim.open_window()
    assert not sim.is_window_opened
    assert sim._world.entity_gizmo_configs == []
    sim._world.window = window
    assert sim.open_window()
    assert sim._world.entity_gizmo_configs == [None]


def test_close_window_leaves_entity_gizmo_lifecycle_to_dexsim() -> None:
    sim = _make_sim_manager(window=object())
    controller = sim.enable_entity_gizmo()

    sim.close_window()

    assert controller.active is True
    assert sim._world.window_closed is True
    assert sim.is_window_opened is False


def test_start_visualization_rejects_open_native_window() -> None:
    sim = object.__new__(SimulationManager)
    sim.sim_config = SimpleNamespace(
        visualization=SimpleNamespace(backend="viser"),
    )
    sim.is_window_opened = True
    sim._visualization_runtime = None

    with pytest.raises(RuntimeError, match="native DexSim window"):
        sim.start_visualization()


@pytest.mark.parametrize("has_cable", [False, True], ids=["empty", "cable-only"])
def test_start_visualization_prepares_only_when_assets_are_declared(
    monkeypatch: pytest.MonkeyPatch,
    has_cable: bool,
) -> None:
    """Viser prepares cable-only scenes but leaves an empty builder open."""

    class _Exporter:
        def __init__(self, sim: SimulationManager, cfg: object) -> None:
            self.sim = sim
            self.cfg = cfg

    class _Runtime:
        def __init__(self, exporter: _Exporter, cfg: object) -> None:
            self.exporter = exporter
            self.cfg = cfg
            self.endpoint = "http://127.0.0.1:8080"
            self.is_running = False
            self.captures = 0

        def start(self) -> None:
            assert self.exporter.sim.prepare.call_count == int(has_cable)
            self.is_running = True

        def capture(self, **_kwargs: object) -> None:
            self.captures += 1

    monkeypatch.setattr(visualization_module, "SceneExporter", _Exporter)
    monkeypatch.setattr(visualization_module, "VisualizationRuntime", _Runtime)

    sim = object.__new__(SimulationManager)
    sim.sim_config = SimpleNamespace(
        visualization=SimpleNamespace(
            backend="viser",
            allow_commands=False,
            viser_server=SimpleNamespace(host="127.0.0.1"),
        )
    )
    sim._spawn_scene = SimpleNamespace(
        builder=SimpleNamespace(is_finalized=False),
    )
    sim._rigid_objects = {}
    sim._rigid_object_groups = {}
    sim._fluid_objects = {}
    sim._deformable_objects = {}
    sim._cable_objects = {"cable": object()} if has_cable else {}
    sim._articulations = {}
    sim._robots = {}
    sim._sensors = {}
    sim._visualization_runtime = None
    sim._visualization_topology_revision = 0
    sim._visualization_manifest_topology_revision = -1
    sim._visualization_error_reported = False
    sim._visualization_sim_step = 0
    sim._visualization_sim_time = 0.0
    sim._visualization_overlays = None
    sim.is_window_opened = False
    sim.prepare = MagicMock()
    sim.sync_render_state = MagicMock()

    runtime = sim.start_visualization()

    assert sim.prepare.call_count == int(has_cable)
    sim.sync_render_state.assert_not_called()
    assert runtime is not None
    assert runtime.captures == 1


@pytest.mark.parametrize(
    "headless,entity_gizmo,backend,expected_gizmo",
    [
        (False, True, "none", True),
        (False, False, "none", False),
        (True, True, "none", False),
        (False, True, "viser", False),
    ],
)
def test_constructor_starts_visualization_after_default_scene(
    monkeypatch: pytest.MonkeyPatch,
    headless: bool,
    entity_gizmo: bool,
    backend: str,
    expected_gizmo: bool,
) -> None:
    lifecycle: list[str] = []
    spawn_scene = MagicMock()
    spawn_scene.builder.prepare_arenas.side_effect = (
        lambda: lifecycle.append("arenas") or []
    )
    world = MagicMock()
    world.set_manual_update.side_effect = lambda _enable: lifecycle.append(
        "explicit_physics"
    )
    world.get_physics_scene.return_value = MagicMock()
    world.get_env.return_value = MagicMock()

    monkeypatch.setattr(
        sim_manager_module.os, "makedirs", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(sim_manager_module.wp, "init", lambda: None)
    monkeypatch.setattr(sim_manager_module.dexsim, "World", lambda _cfg: world)
    monkeypatch.setattr(
        sim_manager_module,
        "SpawnScene",
        lambda *_args, **_kwargs: spawn_scene,
    )
    monkeypatch.setattr(
        sim_manager_module.dexsim, "set_physics_config", lambda **_kwargs: None
    )
    monkeypatch.setattr(
        sim_manager_module.dexsim,
        "set_physics_gpu_memory_config",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        SimulationManager,
        "_convert_sim_config",
        lambda _self, _cfg: SimpleNamespace(renderer=dexsim.types.Renderer.HYBRID),
    )
    monkeypatch.setattr(SimulationManager, "_initialized_process_renderer", False)
    monkeypatch.setattr(
        SimulationManager,
        "enable_physics",
        lambda _self, _enable: lifecycle.append("enable_physics"),
    )
    monkeypatch.setattr(
        SimulationManager,
        "_init_sim_resources",
        lambda _self: lifecycle.append("resources"),
    )
    monkeypatch.setattr(
        SimulationManager,
        "_declare_spawn_default_plane",
        lambda _self: lifecycle.append("plane"),
    )
    monkeypatch.setattr(
        SimulationManager,
        "set_default_background",
        lambda _self: lifecycle.append("background"),
    )
    monkeypatch.setattr(
        SimulationManager,
        "set_default_global_lighting",
        lambda _self: lifecycle.append("lighting"),
    )

    def start_visualization(sim: SimulationManager) -> None:
        lifecycle.append(f"visualization:{sim.num_envs}")

    monkeypatch.setattr(
        SimulationManager,
        "start_visualization",
        start_visualization,
    )
    monkeypatch.setattr(
        SimulationManager,
        "enable_entity_gizmo",
        lambda _self: lifecycle.append("entity_gizmo"),
    )

    sim = object.__new__(SimulationManager)
    sim.instance_id = 0
    SimulationManager.__init__(
        sim,
        SimulationManagerCfg(
            startup_summary="off",
            num_envs=3,
            headless=headless,
            enable_entity_gizmo=entity_gizmo,
            visualization=VisualizationCfg(backend=backend),
        ),
    )

    world.set_manual_update.assert_called_once_with(True)
    assert lifecycle == [
        "explicit_physics",
        "enable_physics",
        "arenas",
        "resources",
        "background",
        "plane",
        "lighting",
        "visualization:3",
    ] + (["entity_gizmo"] if expected_gizmo else [])
    assert sim._spawn_scene is spawn_scene
    assert sim._arenas == []


@pytest.mark.parametrize("in_render_frame", [False, True])
def test_render_camera_group_syncs_state_before_rendering(
    in_render_frame: bool,
) -> None:
    lifecycle: list[str] = []
    sim = object.__new__(SimulationManager)
    sim.is_window_opened = False
    sim._render_state_published = False if in_render_frame else None
    camera = MagicMock(spec=Camera)
    camera.group_id = 3
    camera.group_ids = (3,)
    camera._capture_metadata = {"capture_sequence": 1}
    camera._pending_capture_metadata = {"capture_sequence": 2}
    camera._snapshot_render_metadata.side_effect = lambda: lifecycle.append("metadata")
    other_camera = MagicMock(spec=Camera)
    other_camera.group_id = 4
    other_camera.group_ids = (4,)
    other_camera._capture_metadata = {"capture_sequence": 5}
    sim._sensors = {"selected": camera, "other": other_camera}
    sim.sync_render_state = MagicMock(side_effect=lambda: lifecycle.append("sync"))

    def render(_group_ids: list[int]) -> None:
        assert camera._capture_metadata is None
        assert camera._pending_capture_metadata is None
        lifecycle.append("render")

    sim._world = SimpleNamespace(
        render_camera_group=render,
    )
    sim.poll_viewer = lambda: lifecycle.append("viewer")
    sim._log_scene_summary = lambda: lifecycle.append("summary")

    sim.render_camera_group([3])

    assert lifecycle == ["sync", "render", "metadata"] + (
        [] if in_render_frame else ["viewer"]
    ) + ["summary"]
    assert other_camera._capture_metadata == {"capture_sequence": 5}
    other_camera._snapshot_render_metadata.assert_not_called()


def test_empty_camera_group_does_not_publish_render_state() -> None:
    """State-only observations must not cross the physics-to-render bridge."""
    sim = object.__new__(SimulationManager)
    sim.is_window_opened = False
    sim.sync_render_state = MagicMock()
    sim._world = SimpleNamespace(render_camera_group=MagicMock())
    sim._log_scene_summary = MagicMock()

    sim.render_camera_group([])

    sim.sync_render_state.assert_not_called()
    sim._world.render_camera_group.assert_not_called()
    sim._log_scene_summary.assert_called_once_with()


def test_empty_camera_group_still_publishes_for_an_open_window() -> None:
    sim = object.__new__(SimulationManager)
    sim.is_window_opened = True
    sim._publish_render_state = MagicMock()
    sim._world = SimpleNamespace(render_camera_group=MagicMock())
    sim._log_scene_summary = MagicMock()

    sim.render_camera_group([])

    sim._publish_render_state.assert_called_once_with()
    sim._world.render_camera_group.assert_not_called()


def test_recording_and_viser_share_substep_publication() -> None:
    sim, runtime = _make_visualization_sim_manager()
    sim._window_record_state = _WindowRecordState(
        time_step=0.01,
        max_memory_bytes=1024,
        output_dir="unused",
        video_name="unused",
        save_kwargs={},
        capture_from_sim_update=True,
    )
    sim._capture_window_record_frame = MagicMock()

    sim.update(0.01, 1)

    sim.sync_render_state.assert_called_once_with()
    sim._capture_window_record_frame.assert_called_once()
    assert len(runtime.capture_calls) == 1


def _make_render_frame_sim(*, window=False, viser=False, automatic_sync=False):
    """Track published state through real manager/backend scheduling methods."""
    sim, runtime = _make_visualization_sim_manager()
    sim._sensors = {}
    sim.sim_config.physics_cfg = NewtonPhysicsCfg(sync_to_renderer=automatic_sync)
    sim.sim_config.visualization.backend = "viser" if viser else "none"
    sim.physics = NewtonPhysicsBackend(sim)
    sim.is_window_opened = window
    sim._log_scene_summary = lambda: None
    sim._visualization_manifest_topology_revision = sim._visualization_topology_revision
    state = {"value": 0, "published": None}
    publications = []
    rendered = []
    sim._spawn_scene = SimpleNamespace(
        builder=SimpleNamespace(is_finalized=True, result=object())
    )

    def advance(_dt, *, sync_to_dexsim):
        # Automatic publication must not duplicate the manager's frame.
        assert sync_to_dexsim is False
        state["value"] += 1

    def publish(_result):
        state["published"] = state["value"]
        publications.append(state["value"])

    sim._world.update = advance
    sim._world.render_camera_group = lambda ids: rendered.append(state["published"])
    sim.physics.sync_render_state = publish
    sim.sync_render_state = SimulationManager.sync_render_state.__get__(sim)
    return sim, runtime, state, publications, rendered


@pytest.mark.parametrize("automatic_sync", [None, False, True])
@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize("defer_final_frame", [False, True])
def test_window_publication_respects_consumers_with_all_newton_policies(
    automatic_sync, window, defer_final_frame
):
    sim, _, _, publications, rendered = _make_render_frame_sim(
        window=window, automatic_sync=automatic_sync
    )
    sim._world._flush_render_updates = MagicMock(return_value=0)
    for _ in range(3):
        sim.update(0.01, 1, render_final_step=not defer_final_frame)
        if defer_final_frame:
            with sim.render_frame():
                sim.render_camera_group([])
    assert publications == ([1, 2, 3] if window or automatic_sync is True else [])
    assert rendered == []
    sim._world._flush_render_updates.assert_not_called()


@pytest.mark.parametrize("camera", [False, True])
def test_window_publication_waits_once_for_cameras_and_recording(camera: bool) -> None:
    sim, _, state, publications, rendered = _make_render_frame_sim(window=True)
    completed, recorded = [], []
    sim._world._flush_render_updates = lambda: completed.append(state["published"]) or 0
    sim._world.render_camera_group = lambda _: rendered.append(completed[-1])
    sim._window_record_state = _WindowRecordState(
        time_step=0.01,
        max_memory_bytes=1024,
        output_dir="unused",
        video_name="unused",
        save_kwargs={},
        capture_from_sim_update=True,
    )
    sim._capture_window_record_frame = lambda _: recorded.append(completed[-1])
    for value in (4, 7):
        state["value"] = value
        sim._pending_record_dt = 0.01
        with sim.render_frame():
            assert completed == publications[:-1]
            if camera:
                sim.render_camera_group([1])
                sim.render_camera_group([2])
    assert publications == completed == recorded == [4, 7]
    assert rendered == ([4, 4, 7, 7] if camera else [])


def test_window_camera_wait_failure_retries_without_republishing() -> None:
    sim, _, state, publications, rendered = _make_render_frame_sim(window=True)
    sim._world._flush_render_updates = MagicMock(side_effect=[-1, 0])
    state["value"] = 5
    with sim.render_frame():
        with pytest.raises(
            RuntimeError, match="Native render-state publication failed"
        ):
            sim.render_camera_group([1])
        assert rendered == []
        sim.render_camera_group([1])
        sim.render_camera_group([2])
    assert publications == [5]
    assert rendered == [5, 5]
    assert sim._world._flush_render_updates.call_count == 2


def test_fluid_window_publication_completes_before_reusing_native_staging() -> None:
    sim, _, state, _, rendered = _make_render_frame_sim(window=True)
    sim._fluid_objects = {"water": object()}
    pending = []
    visible = []

    def stage(_result):
        # Native fluid staging drops an update when both copy slots are busy.
        if len(pending) < 2:
            pending.append(state["value"])

    def complete():
        if pending:
            visible[:] = [pending[-1]]
            pending.clear()
        return 0

    sim.physics.sync_render_state = stage
    sim._world._flush_render_updates = complete
    sim._world.render_camera_group = lambda _: rendered.append(visible[-1])
    sim.update(0.01, 3, render_final_step=False)
    with sim.render_frame():
        sim.render_camera_group([1])
    assert rendered == [3]


@pytest.mark.parametrize("prior_steps", [0, 2])
def test_window_record_wait_failure_preserves_due_frame_for_retry(
    prior_steps: int,
) -> None:
    sim, _, state, _, _ = _make_render_frame_sim(window=True)
    sim._window_record_state = _WindowRecordState(
        time_step=(prior_steps + 1) * 0.01,
        max_memory_bytes=1024,
        output_dir="unused",
        video_name="unused",
        save_kwargs={},
        capture_from_sim_update=True,
    )
    recorded = []
    sim._capture_window_record_frame = lambda _: recorded.append(state["published"])
    sim.update(0.01, prior_steps)
    sim._world._flush_render_updates = MagicMock(side_effect=[-1, 0])
    sim.update(0.01, 1, render_final_step=False)
    with pytest.raises(RuntimeError, match="Native render-state publication failed"):
        with sim.render_frame():
            pass
    assert recorded == []
    with sim.render_frame():
        pass
    assert recorded == [prior_steps + 1]
    assert sim._pending_record_dt == 0
    assert sim._window_record_state.accumulated_sim_time == 0


@pytest.mark.parametrize("camera", [False, True])
@pytest.mark.parametrize("record", [False, True])
@pytest.mark.parametrize("viser", [False, True])
def test_final_substep_consumers_share_publication(camera, record, viser):
    sim, runtime, state, publications, rendered = _make_render_frame_sim(viser=viser)
    recorded = []
    if record:
        sim._window_record_state = _WindowRecordState(
            time_step=0.01,
            max_memory_bytes=1024,
            output_dir="unused",
            video_name="unused",
            save_kwargs={},
            capture_from_sim_update=True,
        )
        sim._capture_window_record_frame = lambda _: recorded.append(state["published"])
    sim.update(0.01, 3, render_final_step=False)
    # Interval events may directly edit state after physics. All final-frame
    # consumers must see this edit, not a cached final-substep publication.
    state["value"] = 30
    with sim.render_frame():
        sim.render_camera_group([3] if camera else [])
    expected = [1, 2] if record or viser else []
    if camera or record or viser:
        expected += [30]
    assert publications == expected
    assert rendered == ([30] if camera else [])
    assert recorded == ([1, 2, 30] if record else [])
    assert len(runtime.capture_calls) == (3 if viser else 0)


def test_embodied_substep_actions_preserve_intermediate_window_frames():
    """Action refresh keeps physics-rate recording without extra camera captures."""
    from embodichain.lab.gym.envs import EmbodiedEnv
    from embodichain.lab.gym.envs.managers import ActionManager

    sim, _, state, publications, rendered = _make_render_frame_sim()
    sim._window_record_state = _WindowRecordState(
        time_step=0.01,
        max_memory_bytes=1024,
        output_dir="unused",
        video_name="unused",
        save_kwargs={},
        capture_from_sim_update=True,
    )
    recorded = []
    refreshed = []
    sim._capture_window_record_frame = lambda _: recorded.append(state["published"])
    env = EmbodiedEnv.__new__(EmbodiedEnv)
    env.cfg = SimpleNamespace(sim_steps_per_control=3)
    env.sim_cfg = SimpleNamespace(physics_dt=0.01)
    env.sim = sim
    env.sensors = {}
    env._step_uses_action_manager = True
    manager = ActionManager.__new__(ActionManager)
    manager._substep_terms = (
        SimpleNamespace(
            update_substep=lambda: refreshed.append(state["value"]),
            apply_actions=lambda: None,
        ),
    )
    manager._substep_active_mask = None
    env.action_manager = manager

    env._advance_physics()
    with sim.render_frame():
        sim.render_camera_group([3])

    assert recorded == [1, 2, 3]
    assert publications == [1, 2, 3]
    assert rendered == [3]
    assert refreshed == [1, 2]


def test_render_frames_and_independent_reads_refresh_direct_state_writes():
    sim, _, state, publications, rendered = _make_render_frame_sim()
    for value in (4, 7):
        state["value"] = value  # A reset/pose write without a physics step.
        with sim.render_frame():
            sim.render_camera_group([1])
            sim.render_camera_group([2])
    state["value"] = 9
    sim.render_camera_group([1])
    state["value"] = 12
    sim.render_camera_group([1])
    assert publications == [4, 7, 9, 12]
    assert rendered == [4, 4, 7, 7, 9, 12]


@pytest.mark.parametrize("window", [False, True])
def test_explicit_publication_inside_frame_refreshes_after_state_edit(window):
    sim, _, state, publications, rendered = _make_render_frame_sim(window=window)
    with sim.render_frame():
        sim.render_camera_group([1])
        state["value"] = 5
        sim.sync_render_state()
        sim.render_camera_group([1])
    assert publications == [0, 5]
    assert rendered == [0, 5]


def test_failed_frame_discards_publication_and_preserves_record_cadence():
    sim, _, state, publications, _ = _make_render_frame_sim()
    sim.update(0.01, 1, render_final_step=False)
    with pytest.raises(ValueError, match="observation failed"):
        with sim.render_frame():
            sim.render_camera_group([1])
            raise ValueError("observation failed")
    assert sim._render_state_published is None
    assert sim._pending_record_dt == pytest.approx(0.01)
    state["value"] = 8
    with sim.render_frame():
        sim.render_camera_group([1])
    assert publications == [1, 8]
    assert sim._pending_record_dt == 0


def test_failed_publication_retries_within_the_same_frame():
    sim, _, _, _, _ = _make_render_frame_sim()
    sim.physics.sync_render_state = MagicMock(
        side_effect=[RuntimeError("bridge"), None]
    )
    with sim.render_frame():
        with pytest.raises(RuntimeError, match="bridge"):
            sim.render_camera_group([1])
        sim.render_camera_group([1])
        sim.render_camera_group([2])
    assert sim.physics.sync_render_state.call_count == 2


def test_joint_motor_registration_preserves_manager_arena_order() -> None:
    sim, builder = _make_runtime_control_sim_manager()
    control = sim._register_joint_dc_motor_control("robot", {})
    builder.add_runtime_control.assert_called_once_with(control)
    assert control.target_paths == ("arena_0/robot", "arena_1/robot")


@pytest.mark.parametrize(
    "backend, uid, finalized, error",
    [
        ("default", "robot", False, RuntimeError),
        ("newton", "missing", False, KeyError),
        ("newton", "robot", True, RuntimeError),
    ],
)
def test_joint_motor_registration_rejects_invalid_lifecycle(
    backend, uid, finalized, error
) -> None:
    sim, builder = _make_runtime_control_sim_manager(backend=backend)
    builder.is_finalized = finalized
    with pytest.raises(error):
        sim._register_joint_dc_motor_control(uid, {})
    builder.add_runtime_control.assert_not_called()


def test_register_kinematic_joint_trajectory_expands_each_arena() -> None:
    sim, builder = _make_runtime_control_sim_manager()
    frame_count = 3
    dof_count = 2
    positions = torch.arange(
        sim.num_envs * frame_count * dof_count,
        dtype=torch.float32,
    ).reshape(sim.num_envs, frame_count, dof_count)
    root_poses = np.tile(
        np.eye(4, dtype=np.float32),
        (sim.num_envs, frame_count, 1, 1),
    )

    sim.register_kinematic_joint_trajectory(
        "robot",
        positions,
        fps=50.0,
        root_poses=root_poses,
        joint_names=("joint_b", "joint_a"),
        initialize_pose=True,
    )

    assert builder.add_runtime_control.call_count == sim.num_envs
    for env_index, control_call in enumerate(
        builder.add_runtime_control.call_args_list
    ):
        control = control_call.args[0]
        assert control.target == f"arena_{env_index}/robot"
        assert control.fps == 50.0
        assert control.joint_names == ("joint_b", "joint_a")
        assert control.initialize_pose is True
        np.testing.assert_array_equal(
            control.joint_positions,
            positions[env_index].numpy(),
        )
        np.testing.assert_array_equal(
            control.root_poses,
            root_poses[env_index],
        )


def test_register_kinematic_joint_trajectory_rejects_non_newton_backend() -> None:
    sim, builder = _make_runtime_control_sim_manager(backend="default")
    positions = np.zeros((sim.num_envs, 2, 1), dtype=np.float32)

    with pytest.raises(RuntimeError, match="require the Newton backend"):
        sim.register_kinematic_joint_trajectory("robot", positions)

    builder.add_runtime_control.assert_not_called()


def test_register_kinematic_joint_trajectory_rejects_unknown_asset() -> None:
    sim, builder = _make_runtime_control_sim_manager()
    positions = np.zeros((sim.num_envs, 2, 1), dtype=np.float32)

    with pytest.raises(KeyError, match="missing"):
        sim.register_kinematic_joint_trajectory("missing", positions)

    builder.add_runtime_control.assert_not_called()


def test_register_kinematic_joint_trajectory_rejects_wrong_arena_batch() -> None:
    sim, builder = _make_runtime_control_sim_manager(num_envs=2)
    positions = np.zeros((1, 2, 1), dtype=np.float32)

    with pytest.raises(ValueError, match=r"\(2, frames, dof\)"):
        sim.register_kinematic_joint_trajectory("robot", positions)

    builder.add_runtime_control.assert_not_called()


def test_register_kinematic_joint_trajectory_rejects_finalized_scene() -> None:
    sim, builder = _make_runtime_control_sim_manager()
    builder.is_finalized = True
    positions = np.zeros((sim.num_envs, 2, 1), dtype=np.float32)

    with pytest.raises(RuntimeError, match=r"before SimulationManager\.prepare"):
        sim.register_kinematic_joint_trajectory("robot", positions)

    builder.add_runtime_control.assert_not_called()


def test_register_contact_material_schedule_expands_each_arena() -> None:
    sim, builder = _make_runtime_control_sim_manager()
    friction_track = ((0.0, 0.5), (1.0, 0.1))

    sim.register_contact_material_schedule(
        "robot",
        {"dynamic_friction": friction_track},
        link_names=("left_finger", "right_finger"),
    )

    assert builder.add_runtime_control.call_count == sim.num_envs
    for env_index, control_call in enumerate(
        builder.add_runtime_control.call_args_list
    ):
        control = control_call.args[0]
        assert control.target == f"arena_{env_index}/robot"
        assert control.link_names == ("left_finger", "right_finger")
        assert control.property_names == ("dynamic_friction",)
        np.testing.assert_allclose(control.keyframe_times, (0.0, 1.0))
        np.testing.assert_allclose(control.keyframe_values, (0.5, 0.1))


def test_register_contact_material_schedule_rejects_unknown_asset() -> None:
    sim, builder = _make_runtime_control_sim_manager()

    with pytest.raises(KeyError, match="missing"):
        sim.register_contact_material_schedule(
            "missing",
            {"dynamic_friction": ((0.0, 0.5),)},
        )

    builder.add_runtime_control.assert_not_called()


def test_register_particle_contact_material_schedule_adds_global_control() -> None:
    sim, builder = _make_runtime_control_sim_manager()
    friction_track = ((0.0, 0.5), (1.0, 1.2))

    sim.register_particle_contact_material_schedule(
        {"dynamic_friction": friction_track}
    )

    builder.add_runtime_control.assert_called_once()
    control = builder.add_runtime_control.call_args.args[0]
    np.testing.assert_allclose(
        control.tracks["dynamic_friction"],
        friction_track,
    )


def test_contact_material_schedules_reject_finalized_scene() -> None:
    sim, builder = _make_runtime_control_sim_manager()
    builder.is_finalized = True
    keyframes = {"dynamic_friction": ((0.0, 0.5),)}

    with pytest.raises(RuntimeError, match=r"before SimulationManager\.prepare"):
        sim.register_contact_material_schedule("table", keyframes)
    with pytest.raises(RuntimeError, match=r"before SimulationManager\.prepare"):
        sim.register_particle_contact_material_schedule(keyframes)

    builder.add_runtime_control.assert_not_called()


def test_register_kinematic_nodal_trajectory_expands_each_arena() -> None:
    sim, builder = _make_runtime_control_sim_manager()
    node_indices = np.asarray([0, 2], dtype=np.int32)
    sample_count = 3
    offsets = np.arange(
        sim.num_envs * sample_count * len(node_indices) * 3,
        dtype=np.float32,
    ).reshape(sim.num_envs, sample_count, len(node_indices), 3)

    sim.register_kinematic_nodal_trajectory(
        "cloth",
        node_indices,
        offsets,
        fps=60.0,
        rebuild_self_contact_bvh=True,
    )

    assert builder.add_runtime_control.call_count == sim.num_envs
    for env_index, control_call in enumerate(
        builder.add_runtime_control.call_args_list
    ):
        control = control_call.args[0]
        assert control.target == f"arena_{env_index}/cloth"
        assert control.fps == pytest.approx(60.0)
        assert control.rebuild_self_contact_bvh is True
        np.testing.assert_array_equal(control.node_indices, node_indices)
        np.testing.assert_array_equal(control.position_offsets, offsets[env_index])


def test_register_kinematic_nodal_trajectory_rejects_active_nodes() -> None:
    sim, builder = _make_runtime_control_sim_manager()
    offsets = np.zeros((sim.num_envs, 2, 1, 3), dtype=np.float32)

    with pytest.raises(ValueError, match="ACTIVE particle flag"):
        sim.register_kinematic_nodal_trajectory("cloth", [1], offsets)

    builder.add_runtime_control.assert_not_called()


def test_register_kinematic_nodal_trajectory_rejects_wrong_shape() -> None:
    sim, builder = _make_runtime_control_sim_manager()
    offsets = np.zeros((sim.num_envs, 2, 3), dtype=np.float32)

    with pytest.raises(ValueError, match="position_offsets"):
        sim.register_kinematic_nodal_trajectory("cloth", [0], offsets)

    builder.add_runtime_control.assert_not_called()


def test_register_kinematic_nodal_trajectory_rejects_finalized_scene() -> None:
    sim, builder = _make_runtime_control_sim_manager()
    builder.is_finalized = True
    offsets = np.zeros((sim.num_envs, 2, 1, 3), dtype=np.float32)

    with pytest.raises(RuntimeError, match=r"before SimulationManager\.prepare"):
        sim.register_kinematic_nodal_trajectory("cloth", [0], offsets)

    builder.add_runtime_control.assert_not_called()


def _runtime_control(**attrs: object):
    from dexsim.engine.newton_physics.runtime_control import RuntimeControl

    control = type("RecordingControl", (RuntimeControl,), {})()
    for name, value in attrs.items():
        setattr(control, name, value)
    return control


def test_add_runtime_control_registers_one_scene_control() -> None:
    sim, builder = _make_runtime_control_sim_manager()
    control = _runtime_control()

    assert sim.add_runtime_control(control) == (control,)

    builder.add_runtime_control.assert_called_once_with(control)


def test_add_runtime_control_expands_factory_per_arena() -> None:
    sim, builder = _make_runtime_control_sim_manager(num_envs=3)

    controls = sim.add_runtime_control(
        lambda arena_name, env_index: _runtime_control(
            target=f"{arena_name}/robot", env_index=env_index
        )
    )

    assert [control.target for control in controls] == [
        "arena_0/robot",
        "arena_1/robot",
        "arena_2/robot",
    ]
    assert [control.env_index for control in controls] == [0, 1, 2]
    assert [
        call.args[0] for call in builder.add_runtime_control.call_args_list
    ] == list(controls)


def test_add_runtime_control_rejects_non_control_factory_results() -> None:
    sim, builder = _make_runtime_control_sim_manager()

    with pytest.raises(TypeError, match="RuntimeControl instances"):
        sim.add_runtime_control(lambda arena_name, env_index: object())
    with pytest.raises(TypeError, match="RuntimeControl or a factory"):
        sim.add_runtime_control(object())

    builder.add_runtime_control.assert_not_called()


def test_add_runtime_control_rejects_finalized_scene_and_default_backend() -> None:
    sim, builder = _make_runtime_control_sim_manager()
    builder.is_finalized = True
    with pytest.raises(RuntimeError, match=r"before SimulationManager\.prepare"):
        sim.add_runtime_control(_runtime_control())

    sim, builder = _make_runtime_control_sim_manager(backend="default")
    with pytest.raises(RuntimeError, match="Newton backend"):
        sim.add_runtime_control(_runtime_control())

    builder.add_runtime_control.assert_not_called()


def test_add_robot_resolves_backend_preset_before_declaration() -> None:
    @configclass
    class TestRobotPresetCfg(RobotPresetCfg):
        default: RobotCfg = RobotCfg(uid="selected", fpath="selected.urdf")

    sim = object.__new__(SimulationManager)
    sim.physics = SimpleNamespace(name="default", supports_robot=True, solver_type=None)
    sim.sim_config = SimpleNamespace(physics_cfg=DefaultPhysicsCfg())
    sim._robots = {}
    sim._declare_spawn_articulation = MagicMock(return_value="robot-handle")

    robot = sim.add_robot(TestRobotPresetCfg())

    assert robot == "robot-handle"
    resolved_cfg = sim._declare_spawn_articulation.call_args.args[0]
    assert isinstance(resolved_cfg, RobotCfg)
    assert resolved_cfg.uid == "selected"


def test_add_robot_validates_grippers_with_the_movable_tool_attached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import xml.etree.ElementTree as ET

    source = tmp_path / "body.urdf"
    source.write_text('<robot name="arm"><link name="gripper"/></robot>')
    tool = tmp_path / "tool.urdf"
    tool.write_text(
        '<robot name="tool"><link name="roller"/>'
        '<joint name="axle" type="continuous"><parent link="gripper"/>'
        '<child link="roller"/><axis xyz="0 1 0"/></joint></robot>'
    )
    validate_grippers = MagicMock()
    monkeypatch.setattr(
        "embodichain.lab.sim.utility.gripper_binding.prepare_robot_grippers",
        validate_grippers,
    )
    sim = _make_sim_manager()
    sim.device = torch.device("cpu")
    sim._robots = {}
    sim._spawn_scene = SimpleNamespace(
        builder=SimpleNamespace(is_finalized=False), declare=MagicMock()
    )
    sim._validate_visual_config = MagicMock()
    sim.notify_visualization_topology_changed = MagicMock()

    robot = sim.add_robot(
        RobotCfg(
            uid="arm",
            fpath=str(source),
            gripper_bindings={"eef": {}},
            urdf_attachments=[{"file_path": str(tool)}],
            init_qpos_joint_names=["axle"],
            init_qpos=[0.1],
        )
    )

    validate_grippers.assert_called_once()
    validated = validate_grippers.call_args.args[0]
    assert validated.fpath == robot.cfg.fpath
    assert ET.parse(validated.fpath).find("./joint[@name='axle']") is not None


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("stereo", [False, True])
def test_robot_mounted_camera_creation_and_local_parent_binding(
    enabled: bool, stereo: bool
) -> None:
    sim = _make_camera_attachment_manager()
    sim._spawn_scene.builder.is_finalized = False
    sim._ready_spawn_topology_revision = -1
    sim.physics = SimpleNamespace(supports_robot=True)
    asset, nodes = _make_unbound_camera_parent_asset(sim.num_envs, uid="renamed_robot")
    sim._declare_spawn_articulation = MagicMock(return_value=asset)
    cfg_type = StereoCameraCfg if stereo else CameraCfg
    camera_type = StereoCamera if stereo else Camera
    camera = object.__new__(camera_type)
    camera._is_attached = False
    camera.attach_to_parent_nodes = MagicMock()

    class CameraFactory(camera_type):
        def __new__(cls, sensor_cfg, *_args, **_kwargs):
            camera.cfg = sensor_cfg
            return camera

    sim.SUPPORTED_SENSOR_TYPES = {cfg_type().sensor_type: CameraFactory}
    declaration = cfg_type(
        uid="wrist_camera", extrinsics=CameraCfg.ExtrinsicsCfg(parent="wrist")
    )
    cfg = RobotCfg(
        uid="renamed_robot",
        fpath="robot.urdf",
        sensors=[declaration],
        enable_sensor=enabled,
    )
    assert sim.add_robot(cfg) is asset
    assert declaration.extrinsics.parent == "wrist"
    if enabled:
        assert sim.get_sensor("wrist_camera") is camera
        assert camera.cfg.extrinsics.parent == "renamed_robot/wrist"
        camera.attach_to_parent_nodes.assert_not_called()
        _bind_camera_parent_asset(asset, sim.num_envs)
        sim._spawn_scene.builder.is_finalized = True
        sim._attach_parented_cameras()
        camera.attach_to_parent_nodes.assert_called_once_with(nodes)
    else:
        assert sim._sensors == {}


@pytest.mark.parametrize(
    "invalid", ["duplicate", "registered", "parent", "uid", "owner"]
)
def test_robot_sensor_preflight_precedes_resource_allocation(invalid: str) -> None:
    sim = _make_camera_attachment_manager()
    sim._spawn_scene.builder.result = None
    sim._spawn_scene.builder.is_finalized = False
    sim.physics = SimpleNamespace(supports_robot=True)
    sim._declare_spawn_articulation = MagicMock()
    sim.add_sensor = MagicMock()
    sensor_cfg = CameraCfg(
        uid="camera", extrinsics=CameraCfg.ExtrinsicsCfg(parent="wrist")
    )
    cfg = RobotCfg(
        uid="robot", fpath="robot.urdf", enable_sensor=True, sensors=[sensor_cfg]
    )
    sensor_cfg = cfg.sensors[0]
    if invalid == "duplicate":
        cfg.sensors.append(sensor_cfg)
    elif invalid == "registered":
        sim._sensors["camera"] = object()
    elif invalid == "parent":
        sensor_cfg.extrinsics.parent = None
    elif invalid == "owner":
        sensor_cfg.extrinsics.parent = "other_robot/wrist"
    else:
        sensor_cfg.uid = None
    with pytest.raises(ValueError):
        sim.add_robot(cfg)
    sim._declare_spawn_articulation.assert_not_called()
    sim.add_sensor.assert_not_called()


@pytest.mark.gpu
@pytest.mark.requires_sim
@pytest.mark.parametrize(
    "backend,stereo",
    [
        ("default", False),
        ("default", True),
        ("newton", False),
        ("newton", True),
        ("newton_cable", False),
    ],
)
def test_robot_mounted_camera_backend_lifecycle(
    tmp_path: Path, backend: str, stereo: bool
) -> None:
    """Mounted cameras follow state writes and survive physical topology rebuilds."""
    urdf_path = tmp_path / "camera_robot.urdf"
    urdf_path.write_text("""<robot name="camera_robot">
        <link name="base">
          <inertial><mass value="1"/><inertia ixx="0.01" iyy="0.01"
            izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
          <visual><geometry><box size="0.1 0.1 0.1"/></geometry></visual>
        </link>
        <link name="tool">
          <inertial><mass value="0.1"/><inertia ixx="0.001" iyy="0.001"
            izz="0.001" ixy="0" ixz="0" iyz="0"/></inertial>
          <visual><geometry><box size="0.05 0.05 0.05"/></geometry></visual>
        </link>
        <joint name="joint" type="revolute">
          <parent link="base"/><child link="tool"/><origin xyz="0 0 0.2"/>
          <axis xyz="0 0 1"/><limit lower="-2" upper="2" effort="10" velocity="2"/>
        </joint></robot>""")
    physics_cfg = (
        DefaultPhysicsCfg(device="cpu")
        if backend == "default"
        else NewtonPhysicsCfg(
            device="cuda:0",
            use_cuda_graph=False,
            num_substeps=1,
            solver_cfg={
                "solver_type": "dexuni" if backend == "newton_cable" else "mujoco_warp"
            },
        )
    )
    with SimulationManager(
        SimulationManagerCfg(
            headless=True,
            enable_entity_gizmo=False,
            physics_cfg=physics_cfg,
            render_cfg=RenderCfg(renderer="hybrid"),
        )
    ) as sim:
        camera_cfg = (StereoCameraCfg if stereo else CameraCfg)(
            uid="mounted",
            width=32,
            height=24,
            extrinsics=CameraCfg.ExtrinsicsCfg(parent="tool", pos=(0.1, 0.0, 0.1)),
        )
        robot = sim.add_robot(
            RobotCfg(
                uid="robot",
                fpath=str(urdf_path),
                init_pos=(0.0, 0.0, 0.5),
                enable_sensor=True,
                sensors=[camera_cfg],
            )
        )
        if backend == "newton_cable":
            sim.add_cable_object(
                CableObjectCfg(
                    uid="wire",
                    points=[[0, 0, 0], [0, 0, 0.1], [0, 0, 0.2]],
                    radius=0.01,
                    init_pos=(0.3, 0, 1),
                )
            )
        sim.prepare()
        camera = sim.get_sensor("mounted")
        assert camera.is_attached
        assert camera.cfg.extrinsics.parent == "robot/tool"
        assert camera_cfg.extrinsics.parent == "tool"
        torch.testing.assert_close(
            camera.get_local_pose(to_matrix=True)[0].cpu(),
            camera_cfg.extrinsics.transformation,
        )
        if backend == "newton_cable":
            with pytest.raises(NotImplementedError, match="topology changes"):
                sim.remove_asset("robot")
            assert sim.get_asset("robot") is robot
            assert sim.get_sensor("mounted") is camera and camera.is_attached
            camera.update()
            assert camera.get_data()["color"].shape == (1, 24, 32, 4)
            return
        before = camera.get_arena_pose(to_matrix=True).clone()
        robot.set_qpos(torch.tensor([[0.5]], device=sim.device), target=False)
        sim.sync_render_state()
        assert not torch.allclose(camera.get_arena_pose(to_matrix=True), before)
        camera.update()
        assert camera.get_data()["color"].shape == (1, 24, 32, 4)

        # A second robot uses the standalone default and triggers a scene rebuild.
        sim.add_robot(
            RobotCfg(
                uid="unobserved",
                fpath=str(urdf_path),
                init_pos=(1.0, 0.0, 0.5),
                sensors=[camera_cfg],
            )
        )
        sim.prepare()
        assert sim.get_sensor("mounted") is camera
        assert camera.is_attached
        assert sim.get_sensor_uid_list() == ["mounted"]
        sim.remove_asset("robot")
        assert sim.get_sensor("mounted") is None
        assert not camera.is_attached


def test_default_plane_authors_repeated_uv_before_spawn() -> None:
    sim = object.__new__(SimulationManager)
    sim.sim_config = SimulationManagerCfg()
    sim._spawn_scene = MagicMock()
    sim._spawn_scene.handles.return_value = []
    sim._spawn_default_plane_material = object()

    sim._declare_spawn_default_plane()

    descriptor = sim._spawn_scene.declare.call_args.args[2]
    expected_repeat = 500.0  # One two-metre texture tile across a 1000 m plane.
    np.testing.assert_array_equal(
        descriptor.renders[0].uv_coords,
        np.asarray(
            [
                [0.0, 0.0],
                [expected_repeat, 0.0],
                [expected_repeat, expected_repeat],
                [0.0, expected_repeat],
            ],
            dtype=np.float32,
        ),
    )


def test_ground_plane_can_be_disabled_before_declaration() -> None:
    sim = object.__new__(SimulationManager)
    sim.sim_config = SimulationManagerCfg(enable_ground_plane=False)
    sim._spawn_scene = MagicMock()
    sim._declare_spawn_default_plane()
    sim._spawn_scene.declare.assert_not_called()


def test_ground_plane_uses_explicit_portable_contact_material() -> None:
    from embodichain.lab.sim.cfg import (
        CollisionPropertiesCfg,
        RigidBodyMaterialCfg,
        RigidBodyPhysicsCfg,
    )

    sim = object.__new__(SimulationManager)
    sim.sim_config = SimulationManagerCfg(
        ground_plane_attrs=RigidBodyPhysicsCfg(
            collision_props=CollisionPropertiesCfg(contact_offset=0, rest_offset=0),
            material_props=RigidBodyMaterialCfg(
                dynamic_friction=0.7, static_friction=0.7
            ),
        )
    )
    sim.physics = SimpleNamespace(name="default", solver_type=None)
    sim._spawn_scene = MagicMock()
    sim._spawn_scene.handles.return_value = []
    sim._spawn_default_plane_material = None
    sim._declare_spawn_default_plane()
    collision = sim._spawn_scene.declare.call_args.args[2].collisions[0]
    assert collision.dexsim.contact_offset == 0
    assert collision.dexsim.dynamic_friction == pytest.approx(0.7)
    assert collision.newton.margin == 0
    assert collision.newton.gap == 0
    assert collision.newton.mu == pytest.approx(0.7)


@pytest.mark.parametrize("num_envs", [1, 8])
def test_default_lighting_only_updates_environment_fill(num_envs: int) -> None:
    sim = object.__new__(SimulationManager)
    sim._require_native_renderer = MagicMock()
    sim._env = MagicMock()
    sim._arenas = [MagicMock() for _ in range(num_envs)]
    task_key = MagicMock()
    task_fill = MagicMock()
    existing_lights = {"task_key": task_key, "task_fill": task_fill}
    sim._lights = dict(existing_lights)
    sim.add_light = MagicMock()

    sim.set_default_global_lighting()
    sim.set_default_global_lighting()

    assert sim._lights == existing_lights
    assert task_key.mock_calls == []
    assert task_fill.mock_calls == []
    sim.add_light.assert_not_called()
    sim._env.create_light.assert_not_called()
    for arena in sim._arenas:
        arena.create_light.assert_not_called()
    expected_emission = [0.92, 0.95, 1.0]
    expected_intensity = 80.0
    assert sim._env.set_env_light_emission.call_args_list == [
        call(expected_emission),
        call(expected_emission),
    ]
    assert sim._env.set_env_light_intensity.call_args_list == [
        call(expected_intensity),
        call(expected_intensity),
    ]


@pytest.mark.parametrize("native_renderer", [False, True])
@pytest.mark.parametrize("visible", [False, True])
def test_ground_visibility_only_accesses_native_visuals(
    native_renderer, visible
) -> None:
    plane = MagicMock()
    sim = SimpleNamespace(
        _default_plane=plane,
        has_native_renderer=native_renderer,
    )

    SimulationManager.set_ground_plane_visibility(sim, visible)

    assert sim._spawn_default_plane_visibility is visible
    if native_renderer:
        plane.set_visible.assert_called_once_with(visible)
    else:
        plane.set_visible.assert_not_called()


@pytest.mark.parametrize("native_renderer", [False, True])
def test_ground_visibility_survives_deferred_binding(native_renderer) -> None:
    sim = SimpleNamespace(_default_plane=None, has_native_renderer=native_renderer)
    plane = MagicMock()

    SimulationManager.set_ground_plane_visibility(sim, False)
    SimulationManager._bind_default_plane(sim, plane)
    SimulationManager.set_ground_plane_visibility(sim, True)

    assert sim._default_plane is plane
    assert sim._spawn_default_plane_visibility is True
    assert plane.set_visible.call_args_list == (
        [call(False), call(True)] if native_renderer else []
    )


@pytest.mark.parametrize(
    ("backend", "device", "initializes_direct_gpu"),
    [
        pytest.param("default", torch.device("cpu"), False, id="default-host"),
        pytest.param("default", torch.device("cuda"), True, id="default-accelerator"),
        pytest.param("newton", torch.device("cpu"), False, id="newton-host"),
        pytest.param("newton", torch.device("cuda"), False, id="newton-accelerator"),
    ],
)
def test_prepare_initializes_runtime_for_backend_device_matrix(
    backend: str,
    device: torch.device,
    initializes_direct_gpu: bool,
) -> None:
    result = MagicMock()
    result.topology_revision = 3
    spawn_scene = MagicMock()
    spawn_scene.builder.is_finalized = False
    spawn_scene.builder.result = None
    spawn_scene.commit.return_value = result
    spawn_scene.arena_names = ["arena_0"]
    events: list[str] = []
    spawn_scene.prepare_runtime_config.side_effect = lambda _result: events.append(
        "runtime_config"
    )
    spawn_scene.bind.side_effect = lambda: events.append("bind")

    sim = object.__new__(SimulationManager)
    sim._fluid_objects = {}
    sim.num_envs = 1
    sync_render_state = MagicMock()
    sim.device = device
    sim.sim_config = SimulationManagerCfg(
        physics_cfg=(
            DefaultPhysicsCfg(device=str(device))
            if backend == "default"
            else NewtonPhysicsCfg(device=str(device))
        )
    )
    sim._world = MagicMock()
    backend_cls = (
        DefaultPhysicsBackend if backend == "default" else NewtonPhysicsBackend
    )
    sim.physics = backend_cls(sim)
    sim.physics.sync_render_state = sync_render_state
    sim._world.init_gpu_physics.side_effect = lambda: events.append("gpu_init")
    sim._spawn_scene = spawn_scene
    sim._default_plane = object()
    sim._sensors = {}
    sim._prepared_spawn_topology_revision = -1
    sim._synced_spawn_render_topology_revision = -1
    sim._camera_attachment_topology_revision = -1

    sim.prepare()

    spawn_scene.prepare_runtime_config.assert_called_once_with(result)
    spawn_scene.bind.assert_called_once_with()
    sync_render_state.assert_called_once_with(result)
    sim._world.update.assert_not_called()
    if initializes_direct_gpu:
        sim._world.init_gpu_physics.assert_called_once_with()
        assert events == ["runtime_config", "gpu_init", "bind"]
    else:
        sim._world.init_gpu_physics.assert_not_called()
        assert events == ["runtime_config", "bind"]


def test_manager_delegates_differentiable_runtime_without_backend_name() -> None:
    """Runtime availability is capability-based rather than name-based."""
    runtime = object()
    sim = object.__new__(SimulationManager)
    sim.physics = SimpleNamespace(
        name="third_party",
        differentiable_runtime=runtime,
    )

    assert sim.differentiable_runtime is runtime


def test_prepare_retries_runtime_and_binding_without_recommit() -> None:
    result = MagicMock()
    result.needs_rebuild = False
    result.topology_revision = 3
    spawn_scene = MagicMock()
    spawn_scene.builder.is_finalized = True
    spawn_scene.builder.result = result
    spawn_scene.builder.has_pending_changes = False

    sim = object.__new__(SimulationManager)
    sim._fluid_objects = {}
    sim.num_envs = 1
    sync_render_state = MagicMock()
    prepare_spawn_runtime = MagicMock(side_effect=[RuntimeError("first attempt"), None])
    sim.physics = SimpleNamespace(
        name="default",
        prepare_spawn_runtime=prepare_spawn_runtime,
        sync_render_state=sync_render_state,
    )
    sim.device = torch.device("cuda")
    sim._world = MagicMock()
    sim._spawn_scene = spawn_scene
    sim._sensors = {}
    sim._prepared_spawn_topology_revision = -1
    sim._synced_spawn_render_topology_revision = -1
    sim._camera_attachment_topology_revision = -1

    with pytest.raises(RuntimeError, match="first attempt"):
        sim.prepare()
    sim.prepare()

    spawn_scene.commit.assert_not_called()
    assert prepare_spawn_runtime.call_count == 2
    spawn_scene.bind.assert_called_once_with()
    sync_render_state.assert_called_once_with(result)


def test_prepare_retries_camera_attachment_without_recommit() -> None:
    result = MagicMock()
    result.needs_rebuild = False
    result.topology_revision = 3
    attach_parented_cameras = MagicMock(
        side_effect=[RuntimeError("attach failed"), None]
    )
    spawn_scene = MagicMock()
    spawn_scene.builder.is_finalized = True
    spawn_scene.builder.result = result
    spawn_scene.builder.has_pending_changes = False

    sim = object.__new__(SimulationManager)
    sim._fluid_objects = {}
    sim.num_envs = 1
    sync_render_state = MagicMock()
    sim.physics = SimpleNamespace(
        name="default",
        prepare_spawn_runtime=MagicMock(),
        sync_render_state=sync_render_state,
    )
    sim.device = torch.device("cpu")
    sim._world = MagicMock()
    sim._spawn_scene = spawn_scene
    sim._sensors = {}
    sim._attach_parented_cameras = attach_parented_cameras
    sim._prepared_spawn_topology_revision = -1
    sim._synced_spawn_render_topology_revision = -1
    sim._camera_attachment_topology_revision = -1

    with pytest.raises(RuntimeError, match="attach failed"):
        sim.prepare()
    sim.prepare()
    sim.prepare()

    assert attach_parented_cameras.call_count == 2
    assert sim._camera_attachment_topology_revision == 3
    spawn_scene.commit.assert_not_called()
    sync_render_state.assert_called_once_with(result)


def test_prepare_syncs_render_state_once_per_topology_revision() -> None:
    events: list[str] = []
    result = MagicMock()
    result.needs_rebuild = False
    result.topology_revision = 3
    spawn_scene = MagicMock()
    spawn_scene.builder.is_finalized = True
    spawn_scene.builder.result = result
    spawn_scene.builder.has_pending_changes = False
    spawn_scene.bind.side_effect = lambda: events.append("bind")
    sync_render_state = MagicMock(side_effect=lambda _result: events.append("sync"))

    sim = object.__new__(SimulationManager)
    sim._fluid_objects = {}
    sim.num_envs = 1
    sim.physics = SimpleNamespace(
        name="newton",
        prepare_spawn_runtime=MagicMock(),
        sync_render_state=sync_render_state,
    )
    sim.device = torch.device("cpu")
    sim._world = MagicMock()
    sim._spawn_scene = spawn_scene
    attach_parented_cameras = MagicMock()
    sim._attach_parented_cameras = attach_parented_cameras
    sim._prepared_spawn_topology_revision = -1
    sim._synced_spawn_render_topology_revision = -1
    sim._camera_attachment_topology_revision = -1

    sim.prepare()
    sim.prepare()
    result.topology_revision = 4
    sim.prepare()
    sim.prepare()

    spawn_scene.commit.assert_not_called()
    assert spawn_scene.bind.call_count == 4
    assert sync_render_state.call_count == 2
    sync_render_state.assert_has_calls([call(result), call(result)])
    assert attach_parented_cameras.call_count == 2
    assert sim._camera_attachment_topology_revision == 4
    sim._world.update.assert_not_called()
    assert events == ["bind", "sync", "bind", "bind", "sync", "bind"]


def test_prepare_retries_render_state_sync_without_recommit() -> None:
    result = MagicMock()
    result.needs_rebuild = False
    result.topology_revision = 3
    spawn_scene = MagicMock()
    spawn_scene.builder.is_finalized = True
    spawn_scene.builder.result = result
    spawn_scene.builder.has_pending_changes = False
    sync_render_state = MagicMock(
        side_effect=[RuntimeError("sync failed"), None],
    )

    sim = object.__new__(SimulationManager)
    sim._fluid_objects = {}
    sim.num_envs = 1
    sim.physics = SimpleNamespace(
        name="newton",
        prepare_spawn_runtime=MagicMock(),
        sync_render_state=sync_render_state,
    )
    sim.device = torch.device("cpu")
    sim._world = MagicMock()
    sim._spawn_scene = spawn_scene
    sim._sensors = {}
    sim._prepared_spawn_topology_revision = -1
    sim._synced_spawn_render_topology_revision = -1
    sim._camera_attachment_topology_revision = -1

    with pytest.raises(RuntimeError, match="sync failed"):
        sim.prepare()
    sim.prepare()
    sim.prepare()

    spawn_scene.commit.assert_not_called()
    assert spawn_scene.bind.call_count == 3
    assert sync_render_state.call_count == 2
    sim._world.update.assert_not_called()


@pytest.mark.parametrize("renderer", ["hybrid", "no-render"])
def test_sync_render_state_publishes_current_state_without_stepping(renderer) -> None:
    """Explicit publication makes staged states visible without a physics step."""
    result = MagicMock()
    spawn_scene = MagicMock()
    spawn_scene.builder.is_finalized = True
    spawn_scene.builder.result = result
    staged, visible = {}, {}
    sim = object.__new__(SimulationManager)
    sim.sim_config = SimpleNamespace(render_cfg=RenderCfg(renderer=renderer))
    sim._spawn_scene = spawn_scene
    sim._world = MagicMock()
    sim._render_state_published = False
    sim.physics = SimpleNamespace(
        sync_render_state=lambda _result: staged.update(robot=3)
    )
    sim._refresh_marker_attachments = lambda: staged.update(marker=7)

    def publish():
        visible.update(staged)
        return 0

    sim._world._flush_render_updates.side_effect = publish
    sim.sync_render_state()

    assert visible == ({"robot": 3, "marker": 7} if renderer == "hybrid" else {})
    assert sim._render_state_published is True
    sim._world.update.assert_not_called()


def test_failed_native_render_publication_remains_retryable() -> None:
    sim, _, _, _, _ = _make_render_frame_sim()
    sim._world._flush_render_updates = MagicMock(side_effect=[-1, 0])
    sim._render_state_published = False
    with pytest.raises(RuntimeError, match="Native render-state publication failed"):
        sim.sync_render_state()
    assert sim._render_state_published is False
    sim.sync_render_state()
    assert sim._render_state_published is True


def test_add_camera_uses_owning_manager_render_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = object()
    arenas = [object(), object()]

    sim = object.__new__(SimulationManager)
    sim.sim_config = SimpleNamespace(
        num_envs=len(arenas), render_cfg=RenderCfg(renderer="hybrid")
    )
    sim.device = torch.device("cpu")
    sim._spawn_scene = SimpleNamespace(
        builder=SimpleNamespace(result=object(), is_finalized=False),
        arena_names=("arena_0", "arena_1"),
    )
    sim._world = world
    sim._arenas = arenas
    sim._sensors = {}
    sim._visualization_topology_revision = 0
    sim.SUPPORTED_SENSOR_TYPES = {"Camera": sim_manager_module.Camera}

    monkeypatch.setattr(
        sim_manager_module.Camera,
        "_build_sensor_from_config",
        lambda self, config, device: None,
    )
    monkeypatch.setattr(sim_manager_module.Camera, "reset", lambda self: None)

    sensor = sim.add_sensor(CameraCfg(uid="owned_camera"))

    assert sensor._world is world
    assert sensor._arenas == arenas
    assert sensor.num_instances == len(arenas)


def test_camera_attachment_uses_resolved_nodes_and_tracks_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entities = [MagicMock(), MagicMock()]
    parent_nodes = [object(), object()]
    owner = MagicMock()
    owner.num_envs = len(entities)
    owner.get_world.return_value = object()
    owner.get_env.side_effect = [object(), object()]

    def build_camera(sensor, config, device) -> None:
        sensor._entities[:] = entities

    monkeypatch.setattr(
        sim_manager_module.Camera,
        "_build_sensor_from_config",
        build_camera,
    )
    monkeypatch.setattr(sim_manager_module.Camera, "reset", lambda self: None)

    sensor = sim_manager_module.Camera(
        CameraCfg(
            uid="attached_camera",
            extrinsics=CameraCfg.ExtrinsicsCfg(parent="robot/tool"),
        ),
        owner=owner,
    )

    assert sensor.is_attached is False
    sensor.attach_to_parent_nodes(parent_nodes)

    assert sensor.is_attached is True
    for entity, parent_node in zip(entities, parent_nodes, strict=True):
        entity.attach_node.assert_called_once_with(parent_node)


def test_manager_resolves_camera_parent_before_attachment() -> None:
    parent_nodes = [object(), object()]
    sensor = MagicMock()
    sensor.cfg.extrinsics.parent = "robot/tool"

    sim = object.__new__(SimulationManager)
    sim._resolve_spawn_sensor_parent_nodes = MagicMock(return_value=parent_nodes)

    sim._attach_camera_parent(sensor)

    sim._resolve_spawn_sensor_parent_nodes.assert_called_once_with("robot/tool")
    sensor.attach_to_parent_nodes.assert_called_once_with(parent_nodes)


def test_parented_cameras_include_only_configured_camera_sensors() -> None:
    parented_camera = object.__new__(sim_manager_module.Camera)
    parented_camera._is_attached = False
    parented_camera.cfg = CameraCfg(
        extrinsics=CameraCfg.ExtrinsicsCfg(parent="robot/tool")
    )
    root_camera = object.__new__(sim_manager_module.Camera)
    root_camera.cfg = CameraCfg()
    sim = object.__new__(SimulationManager)
    sim._sensors = {
        "parented": parented_camera,
        "root": root_camera,
        "custom": MagicMock(),
    }
    sim._attach_camera_parent = MagicMock()

    sim._attach_parented_cameras()

    sim._attach_camera_parent.assert_called_once_with(parented_camera)


def test_remove_asset_marks_visualization_topology_dirty() -> None:
    sim, runtime = _make_visualization_sim_manager()
    rigid_object = MagicMock()
    spawn_scene = MagicMock()
    spawn_scene.__contains__.return_value = True
    spawn_scene.result = object()
    sim._spawn_scene = spawn_scene
    sim.prepare = MagicMock()
    sim._rigid_objects = {"cube": rigid_object}
    sim._rigid_object_groups = {}
    sim._fluid_objects = {}
    sim._deformable_objects = {}
    sim._articulations = {}
    sim._robots = {}
    sim._lights = {}
    sim._sensors = {}

    assert sim.remove_asset("cube")

    spawn_scene.remove.assert_called_once_with("cube")
    sim.prepare.assert_called_once_with()
    rigid_object.destroy.assert_not_called()
    assert "cube" not in sim._rigid_objects
    assert sim._visualization_topology_revision == 3
    sim.stop_visualization()
    assert runtime.stopped


def test_stop_visualization_releases_only_picker_owned_gizmo() -> None:
    sim, runtime = _make_visualization_sim_manager()
    picker_gizmo = MagicMock()
    user_gizmo = MagicMock()
    sim._gizmos = {
        "picked": picker_gizmo,
        "user": user_gizmo,
    }
    sim._picker_gizmo = ("picked", None)

    sim.stop_visualization()

    assert runtime.stopped
    assert sim._picker_gizmo is None
    assert sim._gizmos == {"user": user_gizmo}
    picker_gizmo.destroy.assert_called_once_with()
    user_gizmo.destroy.assert_not_called()


def test_add_stereo_camera_marks_visualization_topology_dirty() -> None:
    sim = object.__new__(SimulationManager)
    sensor = object.__new__(sim_manager_module.StereoCamera)
    sim.device = torch.device("cpu")
    sim._sensors = {}
    sim._visualization_topology_revision = 2
    sim.SUPPORTED_SENSOR_TYPES = {
        "StereoCamera": lambda cfg, device: sensor,
    }
    sim.prepare = MagicMock()
    cfg = SimpleNamespace(sensor_type="StereoCamera", uid="cam_high")

    assert sim.add_sensor(cfg) is sensor
    assert sim._visualization_topology_revision == 3


def _make_camera_parent_asset(
    num_envs: int = 2, link_name: str = "wrist"
) -> tuple[SimpleNamespace, list[object]]:
    """Expose only the public articulation API used by attachment resolution."""
    nodes = [object() for _ in range(num_envs)]
    return (
        SimpleNamespace(
            link_names=[link_name],
            num_instances=num_envs,
            get_link_render_nodes=MagicMock(return_value=nodes),
        ),
        nodes,
    )


def _make_unbound_camera_parent_asset(
    num_envs: int, uid: str = "arm"
) -> tuple[sim_manager_module.Articulation, list[object]]:
    """Use the real facade so premature metadata access fails like Newton."""
    asset = sim_manager_module.Articulation(
        RobotCfg(uid=uid, fpath="robot.urdf"), device=torch.device("cpu")
    )
    asset._initialize_spawn_declaration(num_envs)
    nodes = [object() for _ in range(num_envs)]
    asset.get_link_render_nodes = MagicMock(return_value=nodes)
    return asset, nodes


def _bind_camera_parent_asset(
    asset: sim_manager_module.Articulation, num_envs: int
) -> None:
    """Give the declared facade fake per-arena handles with known metadata."""
    asset._entities = [
        SimpleNamespace(get_link_names=lambda: ["wrist"]) for _ in range(num_envs)
    ]


def _make_camera_with_fake_views(
    cfg: CameraCfg, num_envs: int
) -> tuple[Camera, list[MagicMock]]:
    """Exercise real camera pose and attachment logic with CPU-only views."""
    stereo = isinstance(cfg, StereoCameraCfg)
    camera_type = StereoCamera if stereo else Camera
    camera = object.__new__(camera_type)
    camera.cfg = cfg
    camera.device = torch.device("cpu")
    camera._num_instances = num_envs
    camera._is_attached = False
    camera._is_destroyed = False
    native_views = [MagicMock() for _ in range(num_envs * (2 if stereo else 1))]
    for view in native_views:
        view.get_local_pose.return_value = np.eye(4, dtype=np.float32)

    def apply_pose(poses: torch.Tensor, *, rows: list[int] | None, frame: str) -> None:
        assert rows is None and frame == "local"
        for view, pose in zip(native_views, poses, strict=True):
            view.get_local_pose.return_value = pose.numpy().copy()

    camera._scene = SimpleNamespace(topology_revision=1)
    camera._batch_revision = 1
    camera._camera_batch = SimpleNamespace(apply_pose=apply_pose)
    if stereo:
        camera._half_baseline = cfg.left_to_right[:3, 3] * 0.5
        camera._entities = [
            PairCameraView(
                native_views[i], native_views[i + num_envs], cfg.left_to_right.numpy()
            )
            for i in range(num_envs)
        ]
    else:
        camera._entities = native_views
    return camera, native_views


def _make_camera_attachment_manager(num_envs: int = 2) -> SimulationManager:
    sim = object.__new__(SimulationManager)
    sim._fluid_objects = {}
    sim.num_envs = num_envs
    sim.device = torch.device("cpu")
    sim._robots = {}
    sim._articulations = {}
    sim._sensors = {}
    sim._visualization_topology_revision = 0
    sim._arenas = [object() for _ in range(num_envs)]
    result = SimpleNamespace(
        topology_revision=3, needs_rebuild=False, get_arena=MagicMock()
    )
    sim._spawn_scene = SimpleNamespace(
        builder=SimpleNamespace(
            result=result, is_finalized=True, has_pending_changes=False
        ),
        arena_names=[f"arena_{i}" for i in range(num_envs)],
        commit=MagicMock(return_value=result),
        prepare_runtime_config=MagicMock(),
        bind=MagicMock(),
    )
    sim.physics = SimpleNamespace(
        _prepare_scene_build=MagicMock(),
        prepare_spawn_runtime=MagicMock(),
        sync_render_state=MagicMock(),
    )
    sim._default_plane = object()
    sim._ready_spawn_topology_revision = result.topology_revision
    sim._prepared_spawn_topology_revision = result.topology_revision
    sim._synced_spawn_render_topology_revision = result.topology_revision
    sim._camera_attachment_topology_revision = result.topology_revision
    return sim


def test_prepare_retries_deferred_mounted_sensor_after_factory_failure() -> None:
    sim = _make_camera_attachment_manager()
    cfg = CameraCfg(uid="pending")
    sim._pending_mounted_sensors = {"pending": cfg}
    sensor = object()
    sim.add_sensor = MagicMock(side_effect=[RuntimeError("factory failed"), sensor])
    with pytest.raises(RuntimeError, match="factory failed"):
        sim.prepare()
    assert sim._pending_mounted_sensors == {"pending": cfg}
    sim.prepare()
    assert not sim._pending_mounted_sensors
    assert sim.add_sensor.call_count == 2


@pytest.mark.parametrize(
    ("kind", "reserved_name"),
    [
        ("camera", "scan__visual_0_surface_view2"),
        ("point", "scan__visual_0_surface_1"),
    ],
)
def test_render_declaration_rejects_reserved_gaussian_path_before_allocation(
    monkeypatch: pytest.MonkeyPatch, kind: str, reserved_name: str
) -> None:
    sim = _make_camera_attachment_manager()
    sim.sim_config = SimpleNamespace(render_cfg=RenderCfg(renderer="fast-rt"))
    sim._world = object()
    sim._lights = {}
    sim._camera_group_pool = MagicMock()
    sim._camera_group_pool.acquire.side_effect = AssertionError(
        "allocated camera group"
    )
    native = MagicMock()
    native.add_lights.side_effect = AssertionError("allocated lights")
    spawn = object.__new__(SpawnScene)
    spawn._assets = {}
    spawn._reserved_visual_names = {reserved_name}
    spawn.builder = SimpleNamespace(
        result=native,
        is_finalized=False,
        replicate_plan=SimpleNamespace(env_names=lambda: ("arena_0", "arena_1")),
    )
    sim._spawn_scene = spawn

    with pytest.raises(ValueError, match=f"arena_1/{reserved_name}"):
        if kind == "camera":
            sim.add_sensor(CameraCfg(uid="scan__visual_0_surface"))
        else:
            sim.add_light(LightCfg(uid="scan__visual_0_surface", light_type=kind))

    sim._camera_group_pool.acquire.assert_not_called()
    native.add_cameras.assert_not_called()
    native.add_lights.assert_not_called()
    assert not sim._sensors and not sim._lights

    if kind == "point":
        # A global light occupies the root path instead of the reserved arena path.
        native.add_lights.side_effect = None
        light = object()
        monkeypatch.setattr(sim_manager_module, "Light", MagicMock(return_value=light))
        assert sim.add_light(LightCfg(uid=reserved_name, light_type="sun")) is light
        (descriptor,) = native.add_lights.call_args.args[0]
        assert descriptor.name == reserved_name
        assert native.add_lights.call_args.kwargs["arena_names"] == ("default",)


def test_auto_sensor_uid_skips_deferred_mounted_reservations() -> None:
    sim = _make_camera_attachment_manager()
    sim._pending_mounted_sensors = {"camera_0": CameraCfg(uid="camera_0")}
    camera = object.__new__(Camera)

    class Factory(Camera):
        def __new__(cls, cfg, *args, **kwargs):
            camera.cfg = cfg
            return camera

    sim.SUPPORTED_SENSOR_TYPES = {"Camera": Factory}
    sim.add_sensor(CameraCfg())
    assert camera.cfg.uid == "camera_1"
    assert sim.remove_asset("camera_0")
    assert not sim._pending_mounted_sensors


@pytest.mark.parametrize("failure", [None, "parent", "attachment"])
@pytest.mark.parametrize(
    "factory_mode", ["context_class", "context_function", "legacy_function"]
)
def test_context_camera_uses_manager_attachment_at_the_current_revision(
    monkeypatch: pytest.MonkeyPatch,
    failure: str | None,
    factory_mode: str,
) -> None:
    from embodichain.lab.sim.sensors import (
        SensorRegistration,
        register_sensor,
        registry,
    )

    @configclass
    class ContextCameraCfg(CameraCfg):
        sensor_type: str = "ContextCamera"

    sim = _make_camera_attachment_manager()
    asset, nodes = _make_camera_parent_asset()
    sim._robots["arm"] = asset
    cfg = ContextCameraCfg(
        uid="camera",
        extrinsics=CameraCfg.ExtrinsicsCfg(
            parent="missing" if failure == "parent" else "arm/wrist"
        ),
    )
    camera = object.__new__(Camera)
    camera.cfg = cfg
    camera._is_attached = False
    camera.destroy = MagicMock()
    camera._bound_topology = None
    camera._sample_metadata = None
    camera.on_bind = MagicMock()
    camera.on_unbind = MagicMock()
    camera.attach_to_parent_nodes = MagicMock(
        side_effect=(
            RuntimeError("attachment failed")
            if failure == "attachment"
            else lambda parents: setattr(camera, "_is_attached", True)
        )
    )
    calls = []

    class ContextCamera(Camera):
        def __new__(cls, config, *, context):
            calls.append(context.num_instances)
            return camera

    def context_factory(config, *, context):
        return ContextCamera(config, context=context)

    def legacy_factory(config, device):
        calls.append(sim.num_envs)
        return camera

    factory = {
        "context_class": ContextCamera,
        "context_function": context_factory,
        "legacy_function": legacy_factory,
    }[factory_mode]
    monkeypatch.setattr(registry, "_registrations", registry._registrations.copy())
    register_sensor(
        SensorRegistration(
            "ContextCamera",
            ContextCameraCfg,
            factory,
            legacy_factory=factory_mode == "legacy_function",
        )
    )
    if failure:
        with pytest.raises(
            (ValueError, RuntimeError), match="was not found|attachment failed"
        ):
            sim.add_sensor(cfg)
        assert not sim._sensors
        assert calls == ([] if failure == "parent" else [sim.num_envs])
        assert camera.destroy.call_count == int(failure == "attachment")
    else:
        assert sim.add_sensor(cfg) is camera
        assert camera.is_attached
        camera.attach_to_parent_nodes.assert_called_once_with(nodes)
        revision = sim._camera_attachment_topology_revision
        sim.prepare()
        assert sim._camera_attachment_topology_revision == revision
        camera.attach_to_parent_nodes.assert_called_once_with(nodes)


@pytest.mark.parametrize("scene_first", [False, True])
@pytest.mark.parametrize("typed_stereo", [False, True])
@pytest.mark.parametrize("callable_factory", [False, True])
def test_gaussian_capture_rejects_registered_stereo_aliases(
    monkeypatch: pytest.MonkeyPatch,
    scene_first: bool,
    typed_stereo: bool,
    callable_factory: bool,
) -> None:
    from embodichain.lab.sim.sensors import (
        SensorRegistration,
        register_sensor,
        registry,
    )

    @configclass
    class AliasStereoCfg(StereoCameraCfg if typed_stereo else CameraCfg):
        sensor_type: str = "AliasStereo"

    camera = object.__new__(StereoCamera)
    camera.cfg = AliasStereoCfg(uid="stereo")
    camera.destroy = MagicMock()

    class AliasStereo(StereoCamera):
        def __new__(cls, *_args, **_kwargs):
            return camera

    monkeypatch.setattr(registry, "_registrations", registry._registrations.copy())
    register_sensor(
        SensorRegistration(
            "AliasStereo",
            AliasStereoCfg,
            (lambda cfg, device: camera) if callable_factory else AliasStereo,
            legacy_factory=True,
        )
    )
    sim = _make_camera_attachment_manager()
    if scene_first:
        sim._spawn_scene.has_gaussians = True
        with pytest.raises(NotImplementedError, match="StereoCamera"):
            sim.add_sensor(camera.cfg)
        assert sim._sensors == {}
        assert camera.destroy.call_count == int(callable_factory and not typed_stereo)
    else:
        from dexsim.types import Renderer
        from embodichain.lab.sim.cfg import GaussianRenderCfg

        sim._sensors[camera.uid or "stereo"] = camera
        sim.sim_config = SimulationManagerCfg(
            num_envs=1,
            render_cfg=RenderCfg(
                renderer="hybrid",
                gaussian=GaussianRenderCfg(enabled=True),
                denoising=DenoisingCfg(window="off", offscreen="off"),
            ),
        )
        sim.num_envs = 1
        sim.physics.name = "default"
        sim._world = SimpleNamespace(
            get_renderer_type=lambda: Renderer.HYBRID,
            get_gaussian_effective_config=lambda: {"normalized": {"enabled": True}},
        )
        monkeypatch.setattr(
            sim_manager_module, "_has_native_gaussian_renders", lambda desc: True
        )
        # Exercise the actual preflight used when Gaussian USD assets follow a camera.
        with pytest.raises(NotImplementedError, match="StereoCamera"):
            sim._prepare_native_usd_gaussians([object()])


@pytest.mark.parametrize("stereo", [False, True])
@pytest.mark.parametrize("state", ["failed_bind", "pending_changes", "needs_rebuild"])
def test_add_camera_waits_for_parent_readiness_and_next_prepare(
    stereo: bool, state: str
) -> None:
    sim = _make_camera_attachment_manager()
    scene = sim._spawn_scene
    result = scene.builder.result
    asset, nodes = _make_unbound_camera_parent_asset(sim.num_envs)
    sim._robots["arm"] = asset
    cfg_type = StereoCameraCfg if stereo else CameraCfg
    camera_type = StereoCamera if stereo else Camera
    cfg = cfg_type(uid="camera", extrinsics=CameraCfg.ExtrinsicsCfg(parent="arm/wrist"))
    camera = object.__new__(camera_type)
    camera.cfg = cfg
    camera._is_attached = False
    camera.attach_to_parent_nodes = MagicMock(
        side_effect=lambda _nodes: setattr(camera, "_is_attached", True)
    )
    camera._detach_from_parent_nodes = MagicMock()

    existing_cfg = cfg_type(
        uid="existing", extrinsics=CameraCfg.ExtrinsicsCfg(parent="existing_arm/wrist")
    )
    existing, native_views = _make_camera_with_fake_views(existing_cfg, sim.num_envs)
    existing_asset, _ = _make_camera_parent_asset(sim.num_envs)
    sim._robots["existing_arm"] = existing_asset

    class CameraFactory(camera_type):
        def __new__(cls, sensor_cfg, *_args, **_kwargs):
            return existing if sensor_cfg.uid == "existing" else camera

    sim.SUPPORTED_SENSOR_TYPES = {cfg.sensor_type: CameraFactory}
    assert sim.add_sensor(existing_cfg) is existing
    assert existing.is_attached
    runtime_pose = torch.eye(4).unsqueeze(0).repeat(sim.num_envs, 1, 1)
    runtime_pose[:, 0, 3] = 0.25
    existing.set_local_pose(runtime_pose)
    if state == "failed_bind":
        scene.bind.side_effect = RuntimeError("bind failed")
        with pytest.raises(RuntimeError, match="bind failed"):
            sim.prepare()
        scene.bind.side_effect = None
    else:
        # Existing handles can be stale while a rebuild or changes are pending.
        _bind_camera_parent_asset(asset, sim.num_envs)
        asset.get_link_render_nodes.return_value = [object() for _ in nodes]
        if state == "pending_changes":
            scene.builder.has_pending_changes = True
        else:
            result.needs_rebuild = True

    # The scene result exists, but parent handles are unbound or may be stale.
    assert sim.add_sensor(cfg) is camera
    camera.attach_to_parent_nodes.assert_not_called()

    def bind() -> None:
        _bind_camera_parent_asset(asset, sim.num_envs)
        asset.get_link_render_nodes.return_value = nodes

    def commit() -> SimpleNamespace:
        scene.builder.has_pending_changes = False
        result.needs_rebuild = False
        result.topology_revision += 1
        return result

    scene.bind.side_effect = bind
    scene.commit.side_effect = commit
    sim.prepare()

    camera.attach_to_parent_nodes.assert_called_once_with(nodes)
    assert camera.is_attached
    assert existing.is_attached
    if state == "failed_bind":
        # A retry can succeed at the same revision as a previously attached camera.
        scene.commit.assert_not_called()
        assert result.topology_revision == 3
        torch.testing.assert_close(
            existing.get_local_pose(to_matrix=True), runtime_pose
        )
        for view in native_views:
            view.attach_node.assert_called_once()
    else:
        for view in native_views:
            assert view.attach_node.call_count == 2


@pytest.mark.parametrize("stereo", [False, True])
@pytest.mark.parametrize("qualified", [False, True])
def test_eager_articulation_addition_revalidates_existing_camera_parent(
    stereo: bool, qualified: bool
) -> None:
    sim = _make_camera_attachment_manager()
    first_asset, _ = _make_camera_parent_asset(sim.num_envs)
    sim._robots["first"] = first_asset
    cfg_type = StereoCameraCfg if stereo else CameraCfg
    camera_type = StereoCamera if stereo else Camera
    parent = "first/wrist" if qualified else "wrist"
    cfg = cfg_type(uid="camera", extrinsics=CameraCfg.ExtrinsicsCfg(parent=parent))
    camera, native_views = _make_camera_with_fake_views(cfg, sim.num_envs)

    class CameraFactory(camera_type):
        def __new__(cls, *_args, **_kwargs):
            return camera

    sim.SUPPORTED_SENSOR_TYPES = {cfg.sensor_type: CameraFactory}
    assert sim.add_sensor(cfg) is camera
    assert camera.is_attached
    runtime_pose = torch.eye(4).unsqueeze(0).repeat(sim.num_envs, 1, 1)
    runtime_pose[:, 0, 3] = 0.25
    camera.set_local_pose(runtime_pose)

    second_asset, _ = _make_camera_parent_asset(sim.num_envs)
    result = sim._spawn_scene.builder.result

    def declare(*_args) -> SimpleNamespace:
        # Default eagerly adds the asset and advances the revision without rebuild.
        result.topology_revision += 1
        return second_asset

    sim._declare_spawn_articulation = MagicMock(side_effect=declare)
    second_cfg = ArticulationCfg(uid="second", fpath="robot.urdf")
    if qualified:
        assert sim.add_articulation(second_cfg) is second_asset
    else:
        with pytest.raises(ValueError, match="ambiguous"):
            sim.add_articulation(second_cfg)

    sim._spawn_scene.commit.assert_not_called()
    assert result.topology_revision == 4
    assert camera.is_attached
    torch.testing.assert_close(camera.get_local_pose(to_matrix=True), runtime_pose)
    for view in native_views:
        view.attach_node.assert_called_once()


@pytest.mark.parametrize("registry", ["_robots", "_articulations"])
@pytest.mark.parametrize("stereo", [False, True])
@pytest.mark.parametrize("parent", [None, "wrist", "arm/wrist"])
def test_add_camera_attaches_resolved_nodes_only_when_parent_is_configured(
    registry: str, stereo: bool, parent: str | None
) -> None:
    sim = _make_camera_attachment_manager()
    asset, nodes = _make_camera_parent_asset()
    getattr(sim, registry)["arm"] = asset
    cfg_type = StereoCameraCfg if stereo else CameraCfg
    camera_type = StereoCamera if stereo else Camera
    cfg = cfg_type(uid="camera", extrinsics=CameraCfg.ExtrinsicsCfg(parent=parent))
    camera = object.__new__(camera_type)
    camera.cfg = cfg
    camera.attach_to_parent_nodes = MagicMock()

    class CameraFactory(camera_type):
        def __new__(cls, *_args, **_kwargs):
            return camera

    sim.SUPPORTED_SENSOR_TYPES = {cfg.sensor_type: CameraFactory}

    assert sim.add_sensor(cfg) is camera
    assert sim._sensors["camera"] is camera
    assert sim._visualization_topology_revision == 1
    if parent is None:
        camera.attach_to_parent_nodes.assert_not_called()
        asset.get_link_render_nodes.assert_not_called()
    else:
        camera.attach_to_parent_nodes.assert_called_once_with(nodes)
        asset.get_link_render_nodes.assert_called_once_with("wrist")


@pytest.mark.parametrize("stereo", [False, True])
def test_add_camera_validates_parent_before_allocating_views(stereo: bool) -> None:
    sim = _make_camera_attachment_manager()
    factory = MagicMock()
    cfg_type = StereoCameraCfg if stereo else CameraCfg
    camera_type = StereoCamera if stereo else Camera

    class CameraFactory(camera_type):
        def __new__(cls, *_args, **_kwargs):
            factory()
            return object.__new__(camera_type)

    cfg = cfg_type(uid="camera", extrinsics=CameraCfg.ExtrinsicsCfg(parent="missing"))
    sim.SUPPORTED_SENSOR_TYPES = {cfg.sensor_type: CameraFactory}

    with pytest.raises(ValueError, match="was not found"):
        sim.add_sensor(cfg)

    factory.assert_not_called()
    assert sim._sensors == {}
    assert sim._visualization_topology_revision == 0


def test_window_camera_pose_to_look_at_uses_dexsim_world_up() -> None:
    """Captured look-at snippets preserve DexSim's default Z-up controls."""
    pose = np.eye(4, dtype=np.float32)
    pose[:3, 3] = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    eye, look_at, up = SimulationManager._window_camera_pose_to_look_at(pose)

    np.testing.assert_allclose(eye, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(look_at, [1.0, 2.0, 2.0])
    np.testing.assert_allclose(up, [0.0, 0.0, 1.0])


def test_capture_window_returns_owned_picture_and_writes_png(tmp_path: Path) -> None:
    source = np.full((3, 4, 3), 11, dtype=np.uint8)
    sim = _make_sim_manager(window=FakeWindow(source))

    captured = sim.capture_window(save_path=tmp_path / "viewport")

    assert captured is not None
    assert captured.flags.owndata
    np.testing.assert_array_equal(captured, source)
    assert (tmp_path / "viewport.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    source[...] = 0
    assert captured[0, 0, 0] == 11


def test_capture_window_uses_pose_preserving_camera_fallback() -> None:
    sim = _make_sim_manager(window=FakeWindow(np.empty((0,), dtype=np.uint8)))

    captured = sim.capture_window()

    assert captured is not None
    assert captured.shape == (4, 4, 4)
    assert sim._window_capture_camera is not None
    assert sim._window_capture_camera.render_count == 1
    np.testing.assert_array_equal(
        sim._window_capture_camera.last_pose,
        np.eye(4, dtype=np.float32),
    )


def test_capture_window_returns_none_without_an_open_window() -> None:
    sim = _make_sim_manager()

    assert sim.capture_window() is None


def test_capture_window_native_failure_does_not_query_retired_camera(
    tmp_path: Path,
) -> None:
    window = FakeWindow(None)
    window.get_picture = MagicMock(side_effect=RuntimeError("Window is closed"))
    window.get_pose_matrix = MagicMock()
    sim = _make_sim_manager(window=window)

    assert sim.capture_window(tmp_path / "closed.png") is None
    window.get_pose_matrix.assert_not_called()
    assert not (tmp_path / "closed.png").exists()


def test_capture_window_hotkey_saves_one_frame_and_rejects_conflicts(
    tmp_path: Path,
) -> None:
    window = FakeWindow(np.full((2, 2, 3), 3, dtype=np.uint8))
    sim = _make_sim_manager(window=window)

    assert sim.enable_window_capture_hotkey(save_path=tmp_path / "hotkey")
    assert len(window.input_controls) == 1
    sim._publish_render_state = MagicMock()
    owner_thread = threading.get_ident()
    get_picture = window.get_picture

    def read_on_owner_thread() -> np.ndarray:
        assert threading.get_ident() == owner_thread
        return get_picture()

    window.get_picture = MagicMock(side_effect=read_on_owner_thread)
    callback = threading.Thread(
        target=window.input_controls[0].on_key_down,
        args=(dexsim.types.InputKey.SCANCODE_C.value,),
    )
    callback.start()
    callback.join(timeout=1)
    assert not callback.is_alive()
    window.get_picture.assert_not_called()
    assert not (tmp_path / "hotkey.png").exists()

    with sim.render_frame():
        pass

    window.get_picture.assert_called_once()
    assert (tmp_path / "hotkey.png").is_file()

    with pytest.raises(ValueError, match="conflicts"):
        sim.enable_window_capture_hotkey(hotkey=dexsim.types.InputKey.SCANCODE_R)


def test_capture_window_hotkey_discards_requests_from_closed_window(
    tmp_path: Path,
) -> None:
    sim = _make_sim_manager(window=FakeWindow(np.ones((2, 2, 3), dtype=np.uint8)))
    sim._publish_render_state = MagicMock()
    sim.capture_window = MagicMock()
    assert sim.enable_window_capture_hotkey(save_path=tmp_path / "old")
    old_control = sim._window_capture_input_control
    old_control.on_key_down(dexsim.types.InputKey.SCANCODE_C.value)

    sim.close_window()
    sim._world.window = FakeWindow(np.ones((2, 2, 3), dtype=np.uint8))
    assert sim.open_window()
    # A late native callback must not capture the replacement window either.
    old_control.on_key_down(dexsim.types.InputKey.SCANCODE_C.value)
    with sim.render_frame():
        pass
    sim.capture_window.assert_not_called()

    sim._window_capture_input_control.on_key_down(
        dexsim.types.InputKey.SCANCODE_C.value
    )
    with sim.render_frame():
        pass
    sim.capture_window.assert_called_once()


def test_capture_window_hotkey_applies_updated_key_and_output(tmp_path: Path) -> None:
    window = FakeWindow(np.ones((2, 2, 3), dtype=np.uint8))
    sim = _make_sim_manager(window=window)
    sim._publish_render_state = MagicMock()
    assert sim.enable_window_capture_hotkey(save_path=tmp_path / "old", hotkey="c")
    assert sim.enable_window_capture_hotkey(save_path=tmp_path / "new", hotkey="x")
    assert len(window.input_controls) == 1

    window.input_controls[0].on_key_down(dexsim.types.InputKey.SCANCODE_C.value)
    window.input_controls[0].on_key_down(dexsim.types.InputKey.SCANCODE_X.value)
    with sim.render_frame():
        pass

    assert (tmp_path / "new.png").is_file()
    assert not (tmp_path / "old.png").exists()


def test_start_window_record_rejects_invalid_parameters() -> None:
    sim = _make_sim_manager()

    with pytest.raises(RuntimeError, match="FPS must be positive"):
        sim.start_window_record(fps=0, look_at=DEFAULT_LOOK_AT)

    with pytest.raises(RuntimeError, match="max_memory must be positive"):
        sim.start_window_record(fps=20, max_memory=0, look_at=DEFAULT_LOOK_AT)


def test_start_window_record_rejects_concurrent_sessions() -> None:
    sim = _make_sim_manager()
    sim._window_record_state = _WindowRecordState(
        time_step=0.1,
        max_memory_bytes=1024,
        output_dir="/tmp",
        video_name="existing",
        save_kwargs={"fps": 20},
    )

    with pytest.raises(RuntimeError, match="already active"):
        sim.start_window_record(look_at=DEFAULT_LOOK_AT)


def test_headless_recording_uses_sim_time_and_captures_frames() -> None:
    sim = _make_sim_manager()
    lifecycle: list[str] = []
    sim.sync_render_state = MagicMock(side_effect=lambda: lifecycle.append("sync"))
    original_capture = sim._capture_window_record_frame

    def capture(state: _WindowRecordState) -> int:
        lifecycle.append("capture")
        return original_capture(state)

    sim._capture_window_record_frame = capture

    assert sim.start_window_record(look_at=DEFAULT_LOOK_AT, fps=5, max_memory=1)
    state = sim._window_record_state
    assert state is not None
    assert state.capture_from_sim_update is True
    assert state.loop_handle is None
    assert sim._window_record_camera is not None
    assert sim._window_record_camera.is_open() is True
    assert state.fixed_pose is not None
    assert sim._world.thread_runtime.add_loop_calls == []

    sim._step_window_record_from_sim_update(state, physics_dt=0.1)
    assert len(state.frames) == 0
    assert lifecycle == []

    sim._step_window_record_from_sim_update(state, physics_dt=0.1)
    assert len(state.frames) == 1
    assert lifecycle == ["sync", "capture"]
    assert sim._window_record_camera.render_count == 1
    np.testing.assert_allclose(
        sim._window_record_camera.last_pose,
        state.fixed_pose,
    )


@pytest.mark.parametrize("use_sim_time", [None, True])
def test_web_follow_recording_captures_pose_on_creator_thread(use_sim_time) -> None:
    import threading

    from embodichain.lab.visualization._web_viewer import _WebViewer

    sim = _make_sim_manager()
    viewer = object.__new__(_WebViewer)
    viewer.owner = threading.get_ident()
    pose = np.eye(4, dtype=np.float32)
    pose[:3, 3] = [1.0, 2.0, 3.0]
    viewer.camera = SimpleNamespace(get_world_pose=MagicMock(return_value=pose))
    sim._web_viewer = viewer
    sim.sync_render_state = MagicMock()

    assert sim.start_window_record(use_sim_time=use_sim_time, fps=5, max_memory=1)
    state = sim._window_record_state
    assert state.capture_from_sim_update is True
    assert sim._world.thread_runtime.add_loop_calls == []
    sim._step_window_record_from_sim_update(state, physics_dt=0.2)

    assert len(state.frames) == 1
    viewer.camera.get_world_pose.assert_called_once()
    np.testing.assert_array_equal(sim._window_record_camera.last_pose, pose)


def test_web_follow_recording_rejects_wall_time_before_allocating_camera() -> None:
    sim = _make_sim_manager()
    sim._web_viewer = object()

    with pytest.raises(ValueError, match="Web-follow recording requires use_sim_time"):
        sim.start_window_record(use_sim_time=False)

    assert sim._window_record_camera is None
    assert sim._window_record_state is None
    assert sim._world.thread_runtime.add_loop_calls == []


@pytest.mark.parametrize("pose_source", ["fixed_pose", "pose_provider"])
def test_web_custom_recording_pose_retains_wall_time_option(pose_source) -> None:
    sim = _make_sim_manager()
    sim._web_viewer = object()
    pose = np.eye(4, dtype=np.float32)
    pose[:3, 3] = [1.0, 2.0, 3.0]
    source = pose if pose_source == "fixed_pose" else lambda: pose

    assert sim.start_window_record(use_sim_time=False, **{pose_source: source})
    state = sim._window_record_state
    assert state.capture_from_sim_update is False
    callback, _ = sim._world.thread_runtime.add_loop_calls[0]
    callback(0.0)

    assert len(state.frames) == 1
    np.testing.assert_array_equal(sim._window_record_camera.last_pose, pose)


def test_render_thread_recording_does_not_republish_render_state() -> None:
    """Native recording consumes state already published by simulation calls."""
    sim = _make_sim_manager(window=object())
    sim.sync_render_state = MagicMock()
    assert sim.start_window_record(look_at=DEFAULT_LOOK_AT, fps=5, max_memory=1)
    state = sim._window_record_state
    assert state is not None
    assert state.capture_from_sim_update is False
    state.last_capture_time = 0.0

    sim._step_window_record(state)

    assert len(state.frames) == 1
    sim.sync_render_state.assert_not_called()


def test_stop_window_record_waits_for_background_export(monkeypatch) -> None:
    sim = _make_sim_manager()
    assert sim.start_window_record(look_at=DEFAULT_LOOK_AT, fps=5, max_memory=1)
    state = sim._window_record_state
    assert state is not None
    state.frames.append(np.zeros((4, 4, 3), dtype=np.uint8))

    save_call: dict[str, object] = {}

    def fake_save_window_record_worker(
        frames: list[np.ndarray],
        output_dir: str,
        video_name: str,
        save_kwargs: dict[str, object],
    ) -> None:
        save_call["frame_count"] = len(frames)
        save_call["output_dir"] = output_dir
        save_call["video_name"] = video_name
        save_call["save_kwargs"] = save_kwargs

    monkeypatch.setattr(
        sim, "_save_window_record_worker", fake_save_window_record_worker
    )

    assert sim.stop_window_record() is True
    sim.wait_window_record_saves()

    assert save_call["frame_count"] == 1
    assert save_call["save_kwargs"] == {"fps": 5}
    assert sim._window_record_save_threads == []


def test_reset_objects_state_includes_deformable_assets() -> None:
    sim = object.__new__(SimulationManager)
    sim.physics = SimpleNamespace(name="default", _reset_scene_state=lambda *_: None)
    sim._robots = {}
    sim._articulations = {}
    sim._rigid_objects = {}
    sim._rigid_object_groups = {}
    sim._lights = {}
    sim._sensors = {}
    sim._fluid_objects = {}
    sim._visualization_sim_time = 1.25
    sim._deformable_objects = {
        "soft": MagicMock(),
        "cloth": MagicMock(),
    }

    sim.reset_objects_state(env_ids=[1])

    sim._deformable_objects["soft"].reset.assert_called_once_with([1])
    sim._deformable_objects["cloth"].reset.assert_called_once_with([1])
    assert sim.simulation_time == 1.25


def test_scene_reset_delegates_physical_ownership_to_backend() -> None:
    sim = object.__new__(SimulationManager)
    scene_reset = MagicMock(return_value=[1])
    sim.physics = SimpleNamespace(name="third_party", _reset_scene_state=scene_reset)
    robot, cloth, light, camera = (MagicMock() for _ in range(4))
    sim._robots = {"robot": robot}
    sim._deformable_objects = {"cloth": cloth}
    sim._lights = {"light": light}
    sim._sensors = {"camera": camera}

    sim.reset_objects_state(env_ids=[1], excluded_sensor_uids=["camera"])

    scene_reset.assert_called_once_with([1], set())
    robot.reset.assert_not_called()
    cloth.reset.assert_not_called()
    light.reset.assert_called_once_with([1])
    camera.reset.assert_not_called()


def test_mjmpm_reset_uses_resolved_solver_without_deformable_facades(
    monkeypatch,
) -> None:
    scene = SimpleNamespace(reset=MagicMock())
    world = object()
    manager = SimpleNamespace(
        _world=world,
        spawn_result=scene,
        num_envs=3,
        _spawn_scene=SimpleNamespace(arena_names=["left", "middle", "right"]),
        _deformable_objects={},
        _robots={},
        _articulations={},
        _rigid_objects={},
        _rigid_object_groups={},
    )
    monkeypatch.setattr(
        "dexsim.engine.newton_physics.backend_registry.get_newton_backend",
        lambda candidate: (
            SimpleNamespace(uses_mjmpm=True) if candidate is world else None
        ),
    )

    assert NewtonPhysicsBackend(manager)._reset_scene_state([2, 0], set()) == [2, 0]
    scene.reset.assert_called_once_with(arenas=["right", "left"], reset_clock=False)


@pytest.mark.gpu
@pytest.mark.requires_sim
def test_mjmpm_scene_restores_only_selected_arena(tmp_path: Path) -> None:
    from dexsim.engine.newton_physics import DexUniSolverCfg

    from embodichain.lab.sim.cfg import (
        MaterialPointModelCfg,
        RigidObjectCfg,
        VolumeDeformableObjectCfg,
    )
    from embodichain.lab.sim.objects import VolumeDeformableObject
    from embodichain.lab.sim.shapes import CubeCfg
    from embodichain.lab.visualization import SceneExporter

    if "particle_options" not in DexUniSolverCfg.__dataclass_fields__:
        pytest.skip("DexUni MJMPM requires a supporting DexSim SDK.")
    slider = tmp_path / "slider.urdf"
    slider.write_text("""<robot name="slider">
      <link name="base"><inertial><mass value="1"/><inertia ixx=".1" ixy="0" ixz="0" iyy=".1" iyz="0" izz=".1"/></inertial></link>
      <link name="slide"><inertial><mass value="1"/><inertia ixx=".1" ixy="0" ixz="0" iyy=".1" iyz="0" izz=".1"/></inertial></link>
      <joint name="joint" type="prismatic"><parent link="base"/><child link="slide"/><axis xyz="1 0 0"/><limit lower="-1" upper="1" effort="100" velocity="10"/></joint>
    </robot>""")
    sim = SimulationManager(
        SimulationManagerCfg(
            num_envs=2,
            arena_space=2.0,
            headless=True,
            physics_cfg=NewtonPhysicsCfg(
                device="cuda:0",
                physics_dt=0.01,
                num_substeps=1,
                use_cuda_graph=False,
                solver_cfg={
                    "solver_type": "dexuni",
                    "particle_options": {
                        "mpm_options": {
                            "voxel_size": 0.04,
                            "separate_worlds": True,
                            # Published AOT wheels compile this bounded profile.
                            "collider_basis": "S2",
                            "max_active_cell_count": 4096,
                        }
                    },
                },
            ),
        )
    )
    try:
        material = sim.add_deformable_object(
            VolumeDeformableObjectCfg(
                uid="sand",
                init_pos=(0.0, 0.0, 0.5),
                particle_radius=0.01,
                model=MaterialPointModelCfg(
                    sampling={"kind": "lattice", "dims": [2, 2, 2], "spacing": 0.02},
                    physics={"particle_masses": 0.001},
                ),
            )
        )
        cube = sim.add_rigid_object(
            RigidObjectCfg(
                uid="cube",
                body_type="dynamic",
                shape=CubeCfg(size=(0.1, 0.1, 0.1)),
                init_pos=(0.5, 0.0, 0.5),
            )
        )
        arm = sim.add_articulation(
            ArticulationCfg(uid="arm", fpath=str(slider), init_qpos=[0.2])
        )
        sim.prepare()
        assert isinstance(material, VolumeDeformableObject)
        assert sim.get_deformable_object("sand") is material
        assert sim.spawn_result.get_solver_diagnostics()["dexuni_solver"] == "mjmpm"
        initial_points = material.data.nodal_state_w
        initial_cube = cube.get_local_pose(to_matrix=True).clone()
        sim.update(step=4)
        moved_points = material.data.nodal_state_w
        moved_cube = cube.get_local_pose(to_matrix=True).clone()
        assert (moved_points[..., 2] < initial_points[..., 2]).all()
        assert (moved_cube[:, 2, 3] < initial_cube[:, 2, 3]).all()
        command = torch.tensor([[0.35], [0.45]], device=sim.device)
        arm.set_state(
            qpos=command,
            target_qpos=command,
            qvel=command,
            target_qvel=command,
            qf=command,
        )

        with pytest.raises(NotImplementedError, match="complete selected arena"):
            sim.reset_objects_state(env_ids=[1], excluded_uids=["cube"])
        torch.testing.assert_close(material.data.nodal_state_w, moved_points)
        torch.testing.assert_close(cube.get_local_pose(to_matrix=True), moved_cube)
        clock = (sim.simulation_time, sim.physics_step_index)
        sim.reset_objects_state(env_ids=torch.tensor([1], device=sim.device))
        restored = material.data.nodal_state_w
        restored_cube = cube.get_local_pose(to_matrix=True)
        torch.testing.assert_close(restored[0], moved_points[0])
        torch.testing.assert_close(restored[1], initial_points[1])
        torch.testing.assert_close(restored_cube[0], moved_cube[0])
        torch.testing.assert_close(restored_cube[1], initial_cube[1])
        for actual, expected in (
            (arm.get_qpos(), 0.2),
            (arm.get_qpos(target=True), 0.2),
            (arm.get_qvel(), 0.0),
            (arm.get_qvel(target=True), 0.0),
            (arm.get_qf(), 0.0),
        ):
            torch.testing.assert_close(actual[0], command[0])
            torch.testing.assert_close(actual[1], torch.full_like(command[1], expected))
        assert (sim.simulation_time, sim.physics_step_index) == clock

        exporter = SceneExporter(
            sim,
            VisualizationCfg(backend="viser", env_ids=[1], point_cloud_max_points=2),
        )
        exporter.build_manifest()
        captured = exporter.capture(sim_step=clock[1], sim_time=clock[0])
        (cloud,) = captured.frame.overlays.point_clouds
        assert cloud.overlay_id == "material_points/sand/1"
        np.testing.assert_allclose(cloud.points, initial_points[1, [0, -1], :3].cpu())
    finally:
        sim.destroy(exit_process=False)


@pytest.mark.parametrize("solver_type", ["mujoco_warp", "dexuni"])
def test_newton_reset_clears_all_articulations_in_selected_worlds_together(
    solver_type,
) -> None:
    sim = object.__new__(SimulationManager)
    robot = MagicMock()
    articulation = MagicMock()
    native_batch = MagicMock()
    spawn_result = SimpleNamespace(create_articulation_batch=MagicMock())
    spawn_result.create_articulation_batch.return_value = native_batch
    handles = {
        "robot": ("robot_0", "robot_1"),
        "arm": ("arm_0", "arm_1"),
    }
    sim.physics = SimpleNamespace(
        name="newton", solver_type=solver_type, _reset_scene_state=lambda *_: None
    )
    sim.num_envs = 2
    sim._spawn_scene = SimpleNamespace(
        builder=SimpleNamespace(is_finalized=True, result=spawn_result),
        handles=lambda uid: handles[uid],
    )
    sim._robots = {"robot": robot}
    sim._articulations = {"arm": articulation}
    sim._rigid_objects = {}
    sim._rigid_object_groups = {}
    sim._fluid_objects = {}
    sim._deformable_objects = {}
    sim._lights = {}
    sim._sensors = {}

    sim.reset_objects_state(env_ids=[1])

    robot.reset.assert_called_once_with([1], clear_dynamics=False)
    articulation.reset.assert_called_once_with([1], clear_dynamics=False)
    spawn_result.create_articulation_batch.assert_called_once_with(["robot_1", "arm_1"])
    native_batch.clear_dynamics.assert_called_once_with()


@pytest.mark.parametrize("solver_type", ["mujoco_warp", "dexuni"])
def test_newton_reset_rejects_excluding_one_articulation_from_selected_worlds(
    solver_type,
) -> None:
    sim = object.__new__(SimulationManager)
    robot = MagicMock()
    articulation = MagicMock()
    sim.physics = SimpleNamespace(
        name="newton", solver_type=solver_type, _reset_scene_state=lambda *_: None
    )
    sim._robots = {"robot": robot}
    sim._articulations = {"arm": articulation}
    sim._rigid_objects = {}
    sim._rigid_object_groups = {}
    sim._fluid_objects = {}
    sim._deformable_objects = {}
    sim._lights = {}
    sim._sensors = {}

    with pytest.raises(NotImplementedError, match="excluded Newton articulations"):
        sim.reset_objects_state(env_ids=[0], excluded_uids=["robot"])

    robot.reset.assert_not_called()
    articulation.reset.assert_not_called()


def test_newton_non_mujoco_reset_allows_excluding_an_articulation() -> None:
    sim = object.__new__(SimulationManager)
    robot = MagicMock()
    articulation = MagicMock()
    native_batch = MagicMock()
    spawn_result = SimpleNamespace(create_articulation_batch=MagicMock())
    spawn_result.create_articulation_batch.return_value = native_batch
    sim.physics = SimpleNamespace(
        name="newton", solver_type="xpbd", _reset_scene_state=lambda *_: None
    )
    sim.num_envs = 2
    sim._spawn_scene = SimpleNamespace(
        builder=SimpleNamespace(is_finalized=True, result=spawn_result),
        handles=lambda _uid: ("arm_0", "arm_1"),
    )
    sim._robots = {"robot": robot}
    sim._articulations = {"arm": articulation}
    sim._rigid_objects = {}
    sim._rigid_object_groups = {}
    sim._fluid_objects = {}
    sim._deformable_objects = {}
    sim._lights = {}
    sim._sensors = {}

    sim.reset_objects_state(env_ids=[0], excluded_uids=["robot"])

    robot.reset.assert_not_called()
    articulation.reset.assert_called_once_with([0], clear_dynamics=False)
    spawn_result.create_articulation_batch.assert_called_once_with(["arm_0"])
    native_batch.clear_dynamics.assert_called_once_with()


@pytest.mark.parametrize("rebuild", [False, True])
def test_prepare_detaches_camera_before_rebuilding_parent(rebuild: bool) -> None:
    from embodichain.lab.sim.sensors import Camera, CameraCfg

    camera = object.__new__(Camera)
    camera.cfg = CameraCfg(extrinsics=CameraCfg.ExtrinsicsCfg(parent="wrist"))
    camera._is_attached = True
    view = MagicMock()
    camera._entities = [view]
    result = MagicMock(needs_rebuild=rebuild, topology_revision=1)
    scene = MagicMock()
    scene.builder.is_finalized = True
    scene.builder.result = result
    scene.builder.has_pending_changes = False

    def commit():
        assert not camera.is_attached
        view.get_node.return_value.detach_parent.assert_called_once_with()
        return result

    scene.commit.side_effect = commit
    sim = object.__new__(SimulationManager)
    sim._fluid_objects = {}
    sim.num_envs = 1
    sim._spawn_scene = scene
    sim._sensors = {"camera": camera}
    sim._default_plane = object()
    sim.physics = MagicMock()
    sim._attach_parented_cameras = MagicMock()

    sim.prepare()

    assert scene.commit.call_count == int(rebuild)
    assert camera.is_attached == (not rebuild)
    if not rebuild:
        view.get_node.assert_not_called()


def test_replace_rigid_object_commits_only_after_new_declaration() -> None:
    from embodichain.lab.sim.spawn.scene import SpawnScene
    from embodichain.lab.sim.shapes import CubeCfg
    from embodichain.lab.sim.cfg import RigidObjectCfg

    sim = object.__new__(SimulationManager)
    sim.device = torch.device("cpu")
    sim._rigid_objects = {"box": object()}
    sim._spawn_scene = MagicMock(spec=SpawnScene)
    sim._spawn_scene.builder = MagicMock()
    sim._spawn_scene.builder.result = object()
    sim.notify_visualization_topology_changed = MagicMock()
    operations = []
    sim._spawn_scene.remove.side_effect = lambda uid: operations.append("remove")
    sim._spawn_scene.declare.side_effect = lambda *a, **kw: operations.append("add")
    sim.prepare = lambda: operations.append("prepare")
    sim.physics = MagicMock()

    cfg = RigidObjectCfg(uid="box", shape=CubeCfg())
    replacement = sim.replace_rigid_object(cfg)

    assert operations == ["remove", "add", "prepare"]
    assert sim._rigid_objects["box"] is replacement


@pytest.mark.parametrize("backend,num_envs", [("newton", 1), ("dexsim", 2)])
def test_replace_invalid_variants_preserves_existing_spawn_object(backend, num_envs):
    from embodichain.lab.sim.spawn.scene import SpawnScene, _AssetDeclaration
    from embodichain.lab.sim.cfg import RigidObjectCfg
    from embodichain.lab.sim.shapes import CubeCfg
    from dexsim.spawn import ObjectDesc

    old = object()
    original = ObjectDesc(name="box")
    scene = object.__new__(SpawnScene)
    scene._num_envs = num_envs
    scene._assets = {
        "box": _AssetDeclaration(kind="rigid_object", descriptor=original, facade=old)
    }
    objects = [original]
    scene.builder = SimpleNamespace(
        backend=backend,
        is_finalized=False,
        result=None,
        mesh_objects=objects,
        scene_entities=[],
        cables=[],
        particle_sets=[],
        remove_object=MagicMock(side_effect=lambda uid: objects.pop()),
    )
    scene._register_material_batches = MagicMock()
    sim = object.__new__(SimulationManager)
    sim.device = torch.device("cpu")
    sim.physics = SimpleNamespace(
        name="newton" if backend == "newton" else "default", solver_type="mujoco_warp"
    )
    sim._rigid_objects = {"box": old}
    sim._spawn_scene = scene
    sim._validate_visual_config = lambda cfg: None
    cfg = RigidObjectCfg(
        uid="box", shape=CubeCfg(), env_variants={1: RigidObjectCfg(shape=CubeCfg())}
    )

    with pytest.raises(
        (ValueError, NotImplementedError), match="env_variants|Newton backend"
    ):
        sim.replace_rigid_object(cfg)

    assert sim._rigid_objects["box"] is old
    assert scene._assets["box"].descriptor is original
    assert objects == [original]
    scene.builder.remove_object.assert_not_called()
    scene._register_material_batches.assert_not_called()


def test_replace_missing_rigid_object_does_not_mutate_scene() -> None:
    from embodichain.lab.sim.cfg import RigidObjectCfg

    sim = object.__new__(SimulationManager)
    sim._rigid_objects = {}
    sim._spawn_scene = MagicMock()
    with pytest.raises(KeyError, match="missing"):
        sim.replace_rigid_object(RigidObjectCfg(uid="missing"))
    sim._spawn_scene.remove.assert_not_called()


def test_replace_invalid_shape_preserves_existing_object(monkeypatch) -> None:
    from embodichain.lab.sim.cfg import RigidObjectCfg
    from embodichain.lab.sim.shapes import CubeCfg
    import embodichain.lab.sim.sim_manager as manager_module

    sim = object.__new__(SimulationManager)
    old = object()
    sim._rigid_objects = {"box": old}
    sim._spawn_scene = MagicMock()
    sim.physics = MagicMock()

    def reject(*args, **kwargs):
        raise ValueError("invalid geometry")

    monkeypatch.setattr(manager_module, "rigid_desc_from_cfg", reject)
    with pytest.raises(ValueError, match="invalid geometry"):
        sim.replace_rigid_object(
            RigidObjectCfg(uid="box", shape=CubeCfg(size=(0.0, 0.0, 0.0)))
        )
    assert sim._rigid_objects["box"] is old
    sim._spawn_scene.remove.assert_not_called()


@pytest.mark.parametrize("invalid", [None, "duplicate", "missing", "geometry"])
def test_replace_rigid_objects_prevalidates_and_prepares_once(monkeypatch, invalid):
    from embodichain.lab.sim.cfg import RigidObjectCfg
    from embodichain.lab.sim.shapes import CubeCfg
    import embodichain.lab.sim.sim_manager as manager_module

    sim = object.__new__(SimulationManager)
    sim.device = torch.device("cpu")
    old = {"a": object(), "b": object()}
    sim._rigid_objects = old.copy()
    sim._spawn_scene = MagicMock()
    sim._spawn_scene.builder.result = object()
    sim.physics = MagicMock()
    sim.notify_visualization_topology_changed = MagicMock()
    operations = []
    sim._spawn_scene.remove.side_effect = lambda uid: operations.append(("remove", uid))
    sim._spawn_scene.declare.side_effect = (
        lambda kind, uid, *a, **kw: operations.append(("add", uid))
    )
    sim.prepare = lambda: operations.append(("prepare",))
    configs = [RigidObjectCfg(uid=uid, shape=CubeCfg()) for uid in ("a", "b")]
    if invalid == "duplicate":
        configs[1].uid = "a"
    elif invalid == "missing":
        configs[1].uid = "missing"
    elif invalid == "geometry":
        original = manager_module.rigid_desc_from_cfg

        def translate(cfg, **kwargs):
            if cfg.uid == "b":
                raise ValueError("invalid geometry")
            return original(cfg, **kwargs)

        monkeypatch.setattr(manager_module, "rigid_desc_from_cfg", translate)
    if invalid:
        with pytest.raises((ValueError, KeyError)):
            sim.replace_rigid_objects(configs)
        assert operations == []
        assert sim._rigid_objects == old
    else:
        replacements = sim.replace_rigid_objects(configs)
        assert operations == [
            ("remove", "a"),
            ("add", "a"),
            ("remove", "b"),
            ("add", "b"),
            ("prepare",),
        ]
        assert replacements == [sim._rigid_objects["a"], sim._rigid_objects["b"]]
        operations.clear()
        assert sim.replace_rigid_objects([]) == []
        assert operations == []


@pytest.mark.parametrize(
    ("renderer", "backend"),
    [("hybrid", "viser"), ("no-render", "none"), ("no-render", "viser")],
)
def test_marker_group_lifecycle_and_environment_offsets_do_not_step_physics(
    renderer, backend
):
    from embodichain.lab.visualization.markers import MarkerGroupCfg, MarkerPrototypeCfg

    sim, runtime = _make_visualization_sim_manager()
    sim._marker_groups = {}
    sim._native_markers = None
    sim._markers = {}
    sim.sim_config.visualization.backend = backend
    sim.sim_config.render_cfg = SimpleNamespace(renderer=renderer)
    sim.sim_config.num_envs = 1
    sim.arena_offsets = torch.tensor([[10.0, 20.0, 30.0]])
    group = sim.add_marker_group(
        MarkerGroupCfg(
            name="goal",
            prototypes={"sphere": MarkerPrototypeCfg(shape="sphere")},
        )
    )
    assert sim.get_marker_group("goal") is group
    assert sim._native_markers is None
    group.update(translations=[[1, 2, 3]])
    np.testing.assert_allclose(sim.get_marker_overlays()[0].position, [11, 22, 33])
    assert sim._world.physics_updates == []
    assert sim._visualization_sim_step == 0
    with pytest.raises(ValueError, match="already exists"):
        sim.add_marker_group(
            MarkerGroupCfg(name="goal", prototypes={"box": MarkerPrototypeCfg()})
        )
    group.clear()
    assert sim.get_marker_overlays() == ()
    group.update(translations=[[0, 0, 0]])
    assert sim.remove_marker("goal")
    assert sim.get_marker_overlays() == ()
    with pytest.raises(RuntimeError, match="removed"):
        group.update(translations=[[0, 0, 0]])


def test_legacy_marker_arena_names_are_unique_before_registration():
    sim, _ = _make_visualization_sim_manager()
    sim._markers = {}
    sim._arenas = [MagicMock()]
    cfg = MarkerCfg(name="target", axis_xpos=np.eye(4), arena_index=0)
    sim.draw_marker(cfg)
    sim.draw_marker(cfg)
    assert set(sim._markers) == {"target_0", "target_0_1"}


def test_marker_publication_before_prepare_only_uses_existing_manifest():
    from embodichain.lab.visualization.markers import MarkerGroupCfg, MarkerPrototypeCfg

    sim, runtime = _make_visualization_sim_manager()
    sim.sim_config.num_envs = 1
    sim._marker_groups, sim._markers, sim._native_markers = {}, {}, None
    sim.arena_offsets = torch.zeros((1, 3))
    sim._spawn_scene = MagicMock()
    sim._rigid_objects = {"declared_but_not_prepared": object()}
    sim._visualization_manifest_topology_revision = sim._visualization_topology_revision
    sim.start_visualization = MagicMock(side_effect=AssertionError("must not prepare"))
    sim.sync_render_state = MagicMock(side_effect=AssertionError("must not sync"))
    group = sim.add_marker_group(
        MarkerGroupCfg(name="only_markers", prototypes={"box": MarkerPrototypeCfg()})
    )
    group.update(translations=[[0, 0, 0]])
    assert len(runtime.capture_calls) == 1
    assert runtime.capture_calls[-1]["capture_camera_images"] is False
    assert not sim._visualization_error_reported
    sim.prepare.assert_not_called()
    sim.start_visualization.assert_not_called()
    sim.sync_render_state.assert_not_called()
    # Declarations may invalidate captured sources. Wait for explicit host prepare.
    sim._visualization_topology_revision += 1
    group.update(translations=[[1, 0, 0]])
    assert len(runtime.capture_calls) == 1
    assert sim.get_marker_overlays()[0].position[0] == 1
    sim.prepare.assert_not_called()


def _make_attachment_sim():
    from embodichain.lab.visualization.markers import MarkerGroupCfg, MarkerPrototypeCfg

    sim, runtime = _make_visualization_sim_manager()
    sim.sim_config.num_envs = 2
    sim.arena_offsets = torch.tensor([[10.0, 0, 0], [0, 20.0, 0]])
    sim._marker_groups, sim._markers, sim._native_markers = {}, {}, None
    sim._rigid_objects, sim._robots, sim._articulations = {}, {}, {}
    sim._sensors, sim._deformable_objects, sim._rigid_object_groups = {}, {}, {}
    sim._lights = {}
    sim._spawn_scene = MagicMock()
    sim._spawn_scene.builder.is_finalized = True
    sim._spawn_scene.__contains__.side_effect = lambda uid: uid in sim._rigid_objects
    sim.physics.sync_render_state = lambda result: None
    group = sim.add_marker_group(
        MarkerGroupCfg(name="attached", prototypes={"box": MarkerPrototypeCfg()})
    )
    group.update(translations=[[[1, 0, 0]], [[2, 0, 0]]])
    return sim, group


def test_marker_manager_default_batches_root_and_link_attachment_without_prepare():
    sim, group = _make_attachment_sim()
    root = torch.tensor([[2.0, 0, 0, 0, 0, 0, 1], [3.0, 0, 0, 0, 0, 0, 1]])
    tool = torch.tensor([[0.0, 4, 0, 0, 0, 0, 1], [0.0, 5, 0, 0, 0, 0, 1]])
    sim._robots["robot"] = SimpleNamespace(
        is_spawn_bound=True,
        link_names=["tool"],
        get_local_pose=lambda: root,
        get_link_pose=lambda name, env_ids: tool[env_ids],
    )
    assert group.num_envs == sim.num_envs == 2
    group.attach("robot", env_ids=[0])
    group.attach("robot", link_name="tool", env_ids=[1])
    np.testing.assert_allclose(
        [m.position for m in sim.get_marker_overlays()], [[13, 0, 0], [2, 25, 0]]
    )
    root[0, 0] = 4
    tool[1, 1] = 7
    SimulationManager.sync_render_state(sim)
    np.testing.assert_allclose(
        [m.position for m in sim.get_marker_overlays()], [[15, 0, 0], [2, 27, 0]]
    )
    sim.prepare.assert_not_called()
    assert sim._world.physics_updates == []


def test_marker_attachment_update_precedes_recording_and_uses_live_replacement():
    sim, group = _make_attachment_sim()
    pose = torch.tensor([[2.0, 0, 0, 0, 0, 0, 1], [3.0, 0, 0, 0, 0, 0, 1]])
    sim._rigid_objects["target"] = SimpleNamespace(
        is_spawn_bound=True, get_local_pose=lambda: pose
    )
    group.attach("target")
    # Replacing the registry facade must not leave borrowed parent/native handles.
    sim._rigid_objects["target"] = SimpleNamespace(
        is_spawn_bound=True,
        get_local_pose=lambda: pose + torch.tensor([5.0, 0, 0, 0, 0, 0, 0]),
    )
    recorded = []
    sim._window_record_state = SimpleNamespace(capture_from_sim_update=True)
    sim._step_window_record_from_sim_update = lambda state, dt: recorded.append(
        [m.position.copy() for m in sim.get_marker_overlays()]
    )
    sim.update_gizmos = lambda: None
    sim.capture_visualization_safely = lambda **kw: None
    sim._log_scene_summary = lambda: None
    sim.update(step=1)
    np.testing.assert_allclose(recorded[0], [[18, 0, 0], [10, 20, 0]])
    assert len(sim._world.physics_updates) == 1


def test_marker_attachment_removal_detaches_before_destroying_parent():
    sim, group = _make_attachment_sim()
    alive = True

    def pose():
        assert alive, "read destroyed parent"
        return torch.tensor([[2.0, 0, 0, 0, 0, 0, 1], [3.0, 0, 0, 0, 0, 0, 1]])

    def remove(uid):
        nonlocal alive
        alive = False

    sim._rigid_objects["target"] = SimpleNamespace(
        is_spawn_bound=True, get_local_pose=pose
    )
    sim._spawn_scene.remove.side_effect = remove
    group.attach("target")
    assert sim.remove_asset("target")
    SimulationManager.sync_render_state(sim)
    group.update(env_ids=[0], colors=[[0, 1, 0, 0.5]])
    np.testing.assert_allclose(
        [m.position for m in sim.get_marker_overlays()], [[13, 0, 0], [5, 20, 0]]
    )


@pytest.mark.parametrize(
    "target,link,error",
    [
        ("missing", None, KeyError),
        ("unbound", None, RuntimeError),
        ("rigid", "tool", ValueError),
        ("robot", "missing", ValueError),
    ],
)
def test_marker_attach_rejects_missing_unprepared_and_invalid_links(
    target, link, error
):
    sim, group = _make_attachment_sim()
    sim._rigid_objects = {
        "unbound": SimpleNamespace(is_spawn_bound=False),
        "rigid": SimpleNamespace(is_spawn_bound=True),
    }
    sim._robots["robot"] = SimpleNamespace(is_spawn_bound=True, link_names=["tool"])
    with pytest.raises(error):
        group.attach(target, link_name=link)
    np.testing.assert_allclose(
        [m.position for m in group.snapshot()], [[11, 0, 0], [2, 20, 0]]
    )
    sim.prepare.assert_not_called()
    assert sim._world.physics_updates == []


def test_marker_publication_failure_rolls_back_selected_environment_state():
    sim, group = _make_attachment_sim()
    sim._visualization_manifest_topology_revision = sim._visualization_topology_revision

    def fail_capture(**kwargs):
        raise RuntimeError("snapshot capture failed")

    sim._visualization_runtime.capture = fail_capture
    with pytest.raises(RuntimeError, match="snapshot capture failed"):
        group.update(env_ids=[1], translations=[[9, 0, 0], [8, 0, 0]])
    assert group.counts == (1, 1)
    np.testing.assert_allclose(
        [m.position for m in group.snapshot()], [[11, 0, 0], [2, 20, 0]]
    )
    assert sim._visualization_error_reported


def _attach_groups_for_host_update(group_count):
    from embodichain.lab.visualization.markers import MarkerGroupCfg, MarkerPrototypeCfg

    sim, group = _make_attachment_sim()
    pose = torch.tensor([[2.0, 0, 0, 0, 0, 0, 1], [3.0, 0, 0, 0, 0, 0, 1]])
    sim._rigid_objects["target"] = SimpleNamespace(
        is_spawn_bound=True, get_local_pose=lambda: pose
    )
    groups = [group]
    for index in range(1, group_count):
        extra = sim.add_marker_group(
            MarkerGroupCfg(
                name=f"attached_{index}", prototypes={"box": MarkerPrototypeCfg()}
            )
        )
        extra.update(translations=[[[1, 0, 0]], [[2, 0, 0]]])
        groups.append(extra)
    for attached in groups:
        attached.attach("target")
    sim._visualization_manifest_topology_revision = sim._visualization_topology_revision
    runtime = sim._visualization_runtime
    sim.start_visualization = lambda: runtime
    sim.sync_render_state = lambda: SimulationManager.sync_render_state(sim)
    sim.update_gizmos = lambda: None
    sim._log_scene_summary = lambda: None
    runtime.capture_calls.clear()
    return sim, groups, pose


def test_automatic_attachment_capture_failure_does_not_interrupt_physics_or_recording():
    sim, groups, pose = _attach_groups_for_host_update(2)
    pose[:, 0] += 1
    attempts = []

    def fail_capture(**kwargs):
        attempts.append(kwargs)
        raise RuntimeError("worker capture failed")

    sim._visualization_runtime.capture = fail_capture
    recorded = []
    sim._window_record_state = SimpleNamespace(capture_from_sim_update=True)
    sim._step_window_record_from_sim_update = lambda state, dt: recorded.append(
        (sim._visualization_sim_step, groups[0].snapshot()[0].position.copy())
    )
    sim.update(step=2)
    assert len(sim._world.physics_updates) == sim._visualization_sim_step == 2
    assert sim._visualization_sim_time == pytest.approx(0.02)
    assert [step for step, _ in recorded] == [1, 2]
    for _, position in recorded:
        np.testing.assert_allclose(position, [14, 0, 0])
    assert len(attempts) == 1 and attempts[0]["force"] is False
    assert sim._visualization_error_reported


def test_automatic_attachment_native_publication_only_when_parent_changes():
    sim, groups, pose = _attach_groups_for_host_update(1)
    published = []
    sim._native_markers = SimpleNamespace(
        publish=lambda name, markers: published.append((name, markers))
    )
    SimulationManager.sync_render_state(sim)
    assert published == []
    pose[:, 0] += 1
    SimulationManager.sync_render_state(sim)
    SimulationManager.sync_render_state(sim)
    assert len(published) == 1
    np.testing.assert_allclose(published[0][1][0].position, [14, 0, 0])
    assert sim._visualization_runtime.capture_calls == []


@pytest.mark.parametrize(
    "backend,captures_browser",
    [("none", False), ("viser", True), ("dexsim-web", True)],
)
def test_render_frame_only_captures_browser_presentations(
    backend, captures_browser
) -> None:
    sim, *_ = _make_render_frame_sim()
    sim.sim_config.visualization.backend = backend
    sim.capture_visualization_safely = MagicMock()

    with sim.render_frame(force_visualization=True, capture_camera_images=False):
        pass

    if captures_browser:
        sim.capture_visualization_safely.assert_called_once_with(
            force=True, capture_camera_images=False
        )
    else:
        sim.capture_visualization_safely.assert_not_called()


def test_window_updates_attached_markers_without_waiting() -> None:
    sim, _, pose = _attach_groups_for_host_update(1)
    sim.sim_config.visualization.backend = "native"
    sim.is_window_opened = True
    published = []
    sim._native_markers = SimpleNamespace(
        publish=lambda name, markers: published.append(markers[0].position.copy())
    )
    sim._world._flush_render_updates = MagicMock(return_value=0)

    def move_parent(_dt: float) -> None:
        pose[:, 0] += 1

    sim.update(step=2, after_substep=move_parent)

    np.testing.assert_allclose(published, [[14, 0, 0], [15, 0, 0]])
    assert sim.simulation_time == pytest.approx(0.02)
    sim._world._flush_render_updates.assert_not_called()


def test_automatic_attachment_native_failure_preserves_step_accounting():
    sim, groups, pose = _attach_groups_for_host_update(1)
    sim.sim_config.visualization.backend = "none"
    pose[:, 0] += 1

    def fail_publish(name, markers):
        raise RuntimeError("native marker upload failed")

    sim._native_markers = SimpleNamespace(publish=fail_publish)
    sim.update(step=2)
    assert len(sim._world.physics_updates) == sim._visualization_sim_step == 2
    assert sim._visualization_sim_time == pytest.approx(0.02)
    # Failed native publication keeps the previous detached transforms.
    np.testing.assert_allclose(groups[0].snapshot()[0].position, [13, 0, 0])


@pytest.mark.parametrize(
    "renderer_name, use_scene", [("hybrid", False), ("fast-rt", True), ("rt", True)]
)
def test_native_markers_receive_prepared_scene_without_preparing_physics(
    monkeypatch, renderer_name: str, use_scene: bool
) -> None:
    from embodichain.lab.visualization.markers import MarkerGroupCfg, MarkerPrototypeCfg

    sim, _ = _make_visualization_sim_manager()
    sim.sim_config.num_envs = 1
    sim.sim_config.visualization.backend = "native"
    sim.sim_config.render_cfg.renderer = renderer_name
    sim._marker_groups, sim._markers, sim._native_markers = {}, {}, None
    sim.arena_offsets = torch.zeros((1, 3))
    scene = object()
    sim._spawn_scene = SimpleNamespace(
        builder=SimpleNamespace(backend="newton", is_finalized=False, result=scene)
    )
    sim.get_env = MagicMock(side_effect=AssertionError("raw Arena is not the owner"))
    renderer = SimpleNamespace(publish=MagicMock(), remove=MagicMock())
    factory = MagicMock(return_value=renderer)
    monkeypatch.setattr(sim_manager_module, "NativeMarkerRenderer", factory)

    group = sim.add_marker_group(
        MarkerGroupCfg(name="goal", prototypes={"box": MarkerPrototypeCfg()})
    )
    group.update(translations=[[0, 0, 0]])

    factory.assert_called_once_with(scene, use_scene_for_overlays=use_scene)
    renderer.publish.assert_called_once()
    sim.get_env.assert_not_called()
    sim.prepare.assert_not_called()
    sim.sync_render_state.assert_not_called()
    assert sim._world.physics_updates == []


@pytest.mark.parametrize("steps", [0, 1, 4])
def test_after_substep_observer_preserves_manager_and_camera_boundaries(
    steps: int,
) -> None:
    sim, runtime = _make_visualization_sim_manager()
    observed = []
    prepare = sim.prepare
    prepare_calls = []

    def prepare_once():
        prepare_calls.append(True)
        prepare()

    sim.prepare = prepare_once
    sim.update(
        0.01,
        steps,
        after_substep=lambda dt: observed.append(
            (dt, len(sim._world.physics_updates), sim.simulation_time)
        ),
    )
    assert len(prepare_calls) == 1
    assert observed == [
        (0.01, i + 1, pytest.approx((i + 1) * 0.01)) for i in range(steps)
    ]
    assert [item["capture_camera_images"] for item in runtime.capture_calls] == [
        False
    ] * max(0, steps - 1) + ([True] if steps else [])
    sim.update(0.01, 1)
    assert len(observed) == steps  # The observer is not retained for later calls.
    assert sim.simulation_time == pytest.approx((steps + 1) * 0.01)


@pytest.mark.parametrize("process_renderer", ["no-render", "hybrid", "fast-rt", "rt"])
@pytest.mark.parametrize("demand", [False, True])
def test_auto_renderer_uses_process_backend_or_rejects_incompatible_demand(
    monkeypatch, tmp_path, process_renderer, demand
) -> None:
    from embodichain.lab.sim import cfg

    monkeypatch.setattr(cfg, "DEFAULT_RENDERER", "auto")
    monkeypatch.setattr(
        SimulationManager, "_get_process_renderer", lambda: process_renderer
    )
    probe = MagicMock(side_effect=AssertionError("unexpected GPU probe"))
    monkeypatch.setattr(
        "embodichain.lab.sim.utility.render_utils.select_default_renderer", probe
    )
    config = SimulationManagerCfg(headless=True)
    manager = SimpleNamespace(
        _requires_native_renderer=demand,
        _material_cache_dir=tmp_path,
        physics=SimpleNamespace(configure_world=lambda *_: None),
    )
    if process_renderer == "no-render" and demand:
        probe.side_effect = None
        probe.return_value = "hybrid"
        with pytest.raises(RuntimeError, match="Start a new process"):
            SimulationManager._convert_sim_config(manager, config)
    else:
        world = SimulationManager._convert_sim_config(manager, config)
        assert world.renderer == RenderCfg(renderer=process_renderer).to_dexsim_flags()
        probe.assert_not_called()


def test_process_no_render_is_detected_after_world_cleanup(monkeypatch) -> None:
    monkeypatch.setattr(SimulationManager, "_initialized_process_renderer", False)
    monkeypatch.setattr(dexsim, "get_world_num", lambda: 0)
    monkeypatch.setattr(
        dexsim,
        "get_world_config",
        lambda: SimpleNamespace(renderer=dexsim.types.Renderer.NORENDER),
    )
    assert SimulationManager._get_process_renderer() == "no-render"


def test_auto_reuses_unified_process_startup_request(monkeypatch, tmp_path) -> None:
    from dexsim.types import Renderer, RTRenderMode
    from embodichain.lab.sim import cfg

    native_request = dexsim.WorldConfig()
    if not hasattr(native_request, "set_fixed_render_pipeline"):
        pytest.skip("Requires DexSim's unified rendering pipeline.")
    RenderCfg(
        renderer="rt",
        pipeline_residency="fixed",
        denoising=DenoisingCfg(window="off", offscreen="optix"),
        dlss=DLSSCfg(dlss_quality=3),
    ).apply_to_dexsim_config(native_request)
    monkeypatch.setattr(cfg, "DEFAULT_RENDERER", "auto")
    monkeypatch.setattr(SimulationManager, "_initialized_process_renderer", True)
    monkeypatch.setattr(SimulationManager, "_unified_process_request", native_request)
    monkeypatch.setattr(dexsim, "get_world_config", lambda: native_request)
    manager = SimpleNamespace(
        _material_cache_dir=tmp_path,
        physics=SimpleNamespace(configure_world=lambda *_: None),
    )
    config = SimulationManagerCfg(headless=True)

    world = SimulationManager._convert_sim_config(manager, config)

    assert config.render_cfg.renderer == "rt"
    assert world.renderer == Renderer.UNIFIED
    assert world.render_pipeline.residency.name == "FIXED"
    assert world.render_pipeline.offscreen == Renderer.OFFLINERT
    assert world.rt_pipeline_config.offscreen.offline_mode == RTRenderMode.OPTIX_DENOISE
    assert world.dlss_config.dlss_quality == 3


@pytest.mark.parametrize("num_envs,renderer", [(1, "no-render")])
def test_web_rejects_unsupported_world_before_creation(num_envs, renderer) -> None:
    with pytest.raises(ValueError, match="web"):
        SimulationManagerCfg(
            num_envs=num_envs,
            render_cfg=RenderCfg(renderer=renderer),
            visualization=VisualizationCfg(backend="dexsim-web"),
        )


def test_web_config_selects_headless_native_streaming(monkeypatch, tmp_path) -> None:
    from embodichain.lab.visualization import DexSimWebCfg

    runtime_check = MagicMock()
    monkeypatch.setattr(
        "embodichain.lab.visualization._web_viewer._require_webrtc_runtime",
        runtime_check,
    )
    monkeypatch.setattr(SimulationManager, "_get_process_renderer", lambda: None)
    monkeypatch.setattr(
        "embodichain.lab.sim.utility.render_utils.select_default_renderer",
        lambda _: "fast-rt",
    )
    monkeypatch.setattr(dexsim, "WebApplication", object, raising=False)
    native = dexsim.WorldConfig()
    world_fields = SimpleNamespace(
        webrtc_enabled=False,
        raytrace_config=native.raytrace_config,
        postprocess_config=native.postprocess_config,
    )
    monkeypatch.setattr(dexsim, "WorldConfig", lambda: world_fields)
    config = SimulationManagerCfg(
        visualization=VisualizationCfg(
            backend="dexsim-web", web=DexSimWebCfg(port=8766)
        )
    )
    manager = SimpleNamespace(
        _material_cache_dir=tmp_path,
        physics=SimpleNamespace(configure_world=lambda *_: None),
    )
    world = SimulationManager._convert_sim_config(manager, config)
    runtime_check.assert_called_once_with()
    assert config.headless and not world.open_windows
    assert world.webrtc_enabled and world.webrtc_port == 8766
    assert world.webrtc_input_camera == "__embodichain_web_input_disabled"
    assert world.renderer == RenderCfg(renderer="fast-rt").to_dexsim_flags()


def test_web_preflight_reports_missing_dexsim_api(monkeypatch, tmp_path) -> None:
    monkeypatch.delattr(dexsim, "WebApplication", raising=False)
    config = SimulationManagerCfg(visualization=VisualizationCfg(backend="dexsim-web"))
    manager = SimpleNamespace(_material_cache_dir=tmp_path)
    with pytest.raises(RuntimeError, match="WebRTC-enabled DexSim"):
        SimulationManager._convert_sim_config(manager, config)


def test_web_is_a_top_level_mode_independent_of_environment_count():
    config = SimulationManagerCfg(web=True, num_envs=8)
    assert config.web and config.headless
    assert config.visualization.backend == "dexsim-web"
    assert config.num_envs == 8


def test_closed_web_viewer_stays_closed_until_explicit_reopen() -> None:
    sim = object.__new__(SimulationManager)
    sim.sim_config = SimulationManagerCfg(web=True)
    viewer = MagicMock()
    sim._web_viewer = viewer
    sim._visualization_runtime = None
    sim.stop_visualization()
    viewer.close.assert_called_once()
    sim.start_visualization = MagicMock(side_effect=AssertionError("unexpected reopen"))
    assert not sim.capture_visualization(force=True)
    sim.start_visualization.assert_not_called()


def test_web_open_viewer_keeps_information_display_separate_from_input_controls() -> (
    None
):
    sim = object.__new__(SimulationManager)
    sim.sim_config = SimulationManagerCfg(web=True)
    sim._web_viewer = SimpleNamespace(closed=False)
    sim._visualization_runtime = None
    sim._window = None
    sim.start_visualization = MagicMock()
    sim._setup_viewer_controls = MagicMock()
    assert sim.open_viewer()
    assert sim.open_viewer()
    assert sim.visualization_runtime is None
    sim._setup_viewer_controls.assert_not_called()


def test_web_terminal_wait_keeps_polling_without_advancing_physics(monkeypatch) -> None:
    import os

    if os.name == "nt":
        pytest.skip("WebRTC terminal polling runs on its Linux host")
    import threading

    sim = object.__new__(SimulationManager)
    sim.sim_config = SimulationManagerCfg(web=True)
    sim.poll_viewer = MagicMock()
    sim._world = MagicMock()
    reader, writer = os.pipe()
    timer = threading.Timer(0.1, lambda: os.write(writer, b"continue\n"))
    try:
        with os.fdopen(reader) as stream:
            monkeypatch.setattr("sys.stdin", stream)
            timer.start()
            assert sim.wait_for_input() == "continue"
        assert sim.poll_viewer.call_count > 0
        sim._world.update.assert_not_called()
    finally:
        timer.join()
        os.close(writer)


def test_web_terminal_wait_reads_queued_lines_without_waiting_for_new_bytes(
    monkeypatch,
) -> None:
    import os
    import select

    sim = object.__new__(SimulationManager)
    sim.sim_config = SimulationManagerCfg(web=True)
    sim.poll_viewer = MagicMock()
    reader, writer = os.pipe()
    original_select = select.select

    def require_ready(*args):
        ready = original_select(*args)
        assert ready[0], "A queued terminal line must not wait for another write"
        return ready

    try:
        with os.fdopen(reader, encoding="utf-8") as stream:
            monkeypatch.setattr("sys.stdin", stream)
            monkeypatch.setattr(select, "select", require_ready)
            os.write(writer, b"first\nsecond\nlast")
            assert sim.wait_for_input() == "first"
            assert sim.wait_for_input() == "second"
            os.close(writer)
            writer = None
            assert sim.wait_for_input() == "last"
            with pytest.raises(EOFError):
                sim.wait_for_input()
    finally:
        if writer is not None:
            os.close(writer)


def test_web_terminal_partial_unicode_line_keeps_polling_on_creator_thread(
    monkeypatch,
) -> None:
    import os
    import select
    import threading

    sim = object.__new__(SimulationManager)
    sim.sim_config = SimulationManagerCfg(web=True)
    owner = threading.get_ident()
    idle = threading.Event()
    reader, writer = os.pipe()

    def poll():
        assert threading.get_ident() == owner
        if not select.select([reader], [], [], 0)[0]:
            idle.set()

    sim.poll_viewer = poll

    def finish_line():
        # The timeout also unblocks the old implementation so a regression
        # fails an assertion instead of hanging this test indefinitely.
        idle.wait(timeout=1)
        os.write(writer, b"\xa9\n")

    sender = threading.Thread(target=finish_line)
    try:
        with os.fdopen(reader, encoding="utf-8") as stream:
            monkeypatch.setattr("sys.stdin", stream)
            os.write(writer, b"caf\xc3")
            sender.start()
            assert sim.wait_for_input() == "café"
            assert idle.is_set(), "A partial line must not block viewer polling"
    finally:
        sender.join()
        os.close(writer)


def test_stopping_web_visualization_stops_viewer_recording_before_camera_close():
    sim = object.__new__(SimulationManager)
    sim._window_record_state = SimpleNamespace(pose_provider=None, fixed_pose=None)
    viewer = MagicMock()
    sim._web_viewer = viewer
    sim._visualization_runtime = None

    def stop_record():
        sim._window_record_state = None

    def close():
        assert sim._window_record_state is None

    sim.stop_window_record = MagicMock(side_effect=stop_record)
    viewer.close.side_effect = close
    sim.stop_visualization()
    sim.stop_window_record.assert_called_once()
    viewer.close.assert_called_once()


def test_after_substep_marker_refresh_precedes_visualization_capture() -> None:
    sim, groups, pose = _attach_groups_for_host_update(3)
    runtime = sim._visualization_runtime
    events: list[str] = []
    captured_positions: list[np.ndarray] = []
    published_positions: list[np.ndarray] = []
    world_update = sim._world.update
    capture = sim.capture_visualization_safely

    def update_world(dt: float) -> None:
        world_update(dt)
        events.append("physics")

    def after_substep(dt: float) -> None:
        events.append("observer")
        pose[:, 0] += 1

    def publish(name: str, markers: object) -> None:
        events.append("markers")
        published_positions.append(np.array([marker.position for marker in markers]))

    def capture_state(**kwargs: object) -> None:
        events.append("capture")
        captured_positions.append(
            np.array([marker.position for marker in groups[0].snapshot()])
        )
        capture(**kwargs)

    sim._world.update = update_world
    sim._native_markers = SimpleNamespace(publish=publish)
    sim.capture_visualization_safely = capture_state

    sim.update(step=2, after_substep=after_substep)

    assert (
        events
        == ["physics", "observer", "markers", "markers", "markers", "capture"] * 2
    )
    # The fixture's parent poses, marker offsets, and Arena offsets produce
    # these world positions after the observer moves each parent by one unit.
    expected = [[[14, 0, 0], [6, 20, 0]], [[15, 0, 0], [7, 20, 0]]]
    np.testing.assert_allclose(published_positions, np.repeat(expected, 3, axis=0))
    np.testing.assert_allclose(captured_positions, expected)
    assert [call["capture_camera_images"] for call in runtime.capture_calls] == [
        False,
        True,
    ]
    assert [(call["sim_step"], call["force"]) for call in runtime.capture_calls] == [
        (1, False),
        (2, False),
    ]
    groups[0].update(env_ids=[0], translations=[[2, 0, 0]])
    assert len(runtime.capture_calls) == 3
    assert runtime.capture_calls[-1]["force"] is True


def test_deferred_final_frame_refreshes_markers_after_interval_state_writes() -> None:
    sim, groups, pose = _attach_groups_for_host_update(1)
    runtime = sim._visualization_runtime
    rendered, recorded, captured = [], [], []

    def marker_positions():
        return np.array([marker.position for marker in groups[0].snapshot()])

    sim._world.render_camera_group = lambda _: rendered.append(marker_positions())
    sim._window_record_state = SimpleNamespace(capture_from_sim_update=True)
    sim._step_window_record_from_sim_update = lambda _state, _dt: recorded.append(
        marker_positions()
    )
    capture = sim.capture_visualization_safely

    def capture_markers(**kwargs: object) -> None:
        capture(**kwargs)
        captured.append(marker_positions())

    sim.capture_visualization_safely = capture_markers

    def after_substep(_dt: float) -> None:
        pose[:, 0] += 1

    sim.update(step=1, after_substep=after_substep, render_final_step=False)
    assert runtime.capture_calls == []
    assert rendered == recorded == []
    np.testing.assert_allclose(marker_positions(), [[14, 0, 0], [6, 20, 0]])

    # Gym interval events may change the parent after the final physics substep.
    pose[:, 0] += 5
    with sim.render_frame():
        sim.render_camera_group([0])

    expected = [[19, 0, 0], [11, 20, 0]]
    np.testing.assert_allclose(rendered, [expected])
    np.testing.assert_allclose(recorded, [expected])
    np.testing.assert_allclose(captured, [expected])
    assert len(runtime.capture_calls) == 1
    assert len(sim._world.physics_updates) == 1


def test_marker_update_in_observer_waits_for_deferred_final_frame() -> None:
    sim, groups, pose = _attach_groups_for_host_update(2)
    runtime = sim._visualization_runtime

    def after_substep(_dt: float) -> None:
        pose[:, 0] += 1
        groups[1].set_visibility(False)

    sim.update(step=1, after_substep=after_substep, render_final_step=False)

    assert runtime.capture_calls == []
    assert all(not marker.visible for marker in groups[1].snapshot())
    np.testing.assert_allclose(
        [marker.position for marker in groups[0].snapshot()],
        [[14, 0, 0], [6, 20, 0]],
    )
    with sim.render_frame():
        pass
    assert len(runtime.capture_calls) == 1
    assert runtime.capture_calls[0]["sim_step"] == 1


def test_reset_fluids_selects_rows_and_honors_exclusions():
    sim = object.__new__(SimulationManager)
    sim.physics = NewtonPhysicsBackend(sim)
    sim.num_envs = 2
    for name in (
        "_robots",
        "_articulations",
        "_rigid_objects",
        "_rigid_object_groups",
        "_lights",
        "_sensors",
        "_deformable_objects",
    ):
        setattr(sim, name, {})
    fluid, excluded_fluid = MagicMock(), MagicMock()
    sim._fluid_objects = {"water": fluid, "other_fluid": excluded_fluid}
    sim.reset_objects_state(env_ids=[1], excluded_uids=["other_fluid"])
    excluded_fluid.reset.assert_not_called()
    fluid.reset.assert_called_once_with([1])


@pytest.mark.usefixtures("requires_particle_contact_material")
def test_targeted_particle_material_schedule_expands_arena_paths() -> None:
    from dexsim.engine import newton_physics
    from dexsim.engine.newton_physics.runtime_control import GraphRuntimeControl

    if not hasattr(newton_physics, "DexUniParticleContactMaterialSchedule"):
        pytest.skip("Targeted particle schedules require a supporting DexSim build.")
    sim, builder = _make_runtime_control_sim_manager()
    sim.register_particle_contact_material_schedule(
        {"dynamic_friction": ((0.0, 0.5), (1.0, 1.2))}, uid="cloth"
    )
    controls = [call.args[0] for call in builder.add_runtime_control.call_args_list]
    assert [control.target for control in controls] == [
        "arena_0/cloth",
        "arena_1/cloth",
    ]
    assert all(isinstance(control, GraphRuntimeControl) for control in controls)


def test_targeted_particle_material_schedule_rejects_unknown_uid() -> None:
    sim, builder = _make_runtime_control_sim_manager()
    with pytest.raises(KeyError, match="missing"):
        sim.register_particle_contact_material_schedule(
            {"stiffness": ((0.0, 1000.0),)}, uid="missing"
        )
    builder.add_runtime_control.assert_not_called()


def test_targeted_particle_material_schedule_validates_before_registration() -> None:
    sim, builder = _make_runtime_control_sim_manager()
    sim._spawn_scene.arena_names = ("arena_0",)
    with pytest.raises(RuntimeError, match="arena count"):
        sim.register_particle_contact_material_schedule(
            {"stiffness": ((0.0, 1000.0),)}, uid="cloth"
        )
    builder.add_runtime_control.assert_not_called()


@pytest.mark.parametrize("enabled", [False, True])
def test_configure_collision_when_ground_is_disabled(enabled):
    from embodichain.lab.sim.sim_manager import SimulationManager

    manager = SimpleNamespace(
        spawn_result=None, sim_config=SimpleNamespace(enable_ground_plane=False)
    )
    if enabled:
        with pytest.raises(ValueError, match="ground plane is disabled"):
            SimulationManager.configure_ground_plane_collision(manager, enabled=True)
    else:
        assert (
            SimulationManager.configure_ground_plane_collision(manager, enabled=False)
            is None
        )


@pytest.mark.parametrize("explicit", [False, True])
def test_group_file_batches_reject_before_losing_appearance(explicit):
    from embodichain.lab.sim.cfg import (
        RigidObjectCfg,
        RigidObjectGroupCfg,
        VisualElementCfg,
    )
    from embodichain.lab.sim.shapes import (
        CompoundShapeCfg,
        CubeCfg,
        MeshCfg,
        MeshCollisionCfg,
        ShapePartCfg,
    )
    from embodichain.lab.sim.sim_manager import SimulationManager

    mesh = MeshCfg(
        fpath="part.obj", collision=MeshCollisionCfg(approximation="convex_hull")
    )
    if explicit:
        member = RigidObjectCfg(
            shape=CubeCfg(),
            visuals=[
                VisualElementCfg(id="file", representation=mesh),
                VisualElementCfg(id="box", representation=CubeCfg()),
            ],
        )
    else:
        member = RigidObjectCfg(
            shape=CompoundShapeCfg(
                parts=[
                    ShapePartCfg(shape=mesh),
                    ShapePartCfg(shape=CubeCfg()),
                ]
            )
        )
    cfg = RigidObjectGroupCfg(uid="group", rigid_objects={"piece": member})
    with pytest.raises(NotImplementedError, match="declare individual RigidObjects"):
        SimulationManager.add_rigid_object_group(SimpleNamespace(), cfg)
