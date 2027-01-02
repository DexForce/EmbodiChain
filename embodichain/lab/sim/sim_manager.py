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

from collections.abc import Mapping
from embodichain.lab.sim._lifecycle import _clear_failure_frames
from embodichain.lab.sim.cfg.fluid import FluidObjectCfg
from embodichain.lab.sim.objects.fluid import FluidObject

import os
import gc
import queue
import struct
import time
import threading
import zlib
from contextlib import contextmanager
import math
import dexsim
import torch
import numpy as np
import warp as wp

from pathlib import Path
from types import MappingProxyType, TracebackType
from tempfile import TemporaryDirectory
from uuid import uuid4
from copy import deepcopy
from datetime import datetime
from functools import cached_property, partial
from numbers import Integral
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Literal,
    Mapping,
    Sequence,
    Union,
)
from dataclasses import dataclass, asdict, field, MISSING, replace

_ContactValue = (
    float | Sequence[float] | Sequence[Sequence[float]] | np.ndarray | torch.Tensor
)
_CONTACT_FIELDS = {
    "dynamic_friction": "mu",
    "torsional_friction": "mu_torsional",
    "rolling_friction": "mu_rolling",
    **{
        name: name
        for name in ("ke", "kd", "kf", "ka", "kh", "restitution", "solimp", "solmix")
    },
}

# Global cache directories
SIM_CACHE_DIR = Path.home() / ".cache" / "embodichain_cache"
MATERIAL_CACHE_DIR = SIM_CACHE_DIR / "mat_cache"
CONVEX_DECOMP_DIR = SIM_CACHE_DIR / "convex_decomposition"
REACHABLE_XPOS_DIR = SIM_CACHE_DIR / "robot_reachable_xpos"


def _is_usd_path(path: object | None) -> bool:
    """Return whether a source path is a USD stage."""
    return path is not None and str(path).lower().endswith(
        (".usd", ".usda", ".usdc", ".usdz")
    )


from dexsim.types import (
    ActorType,
    Backend,
    Renderer,
)
from dexsim.core import TASK_RETURN
from dexsim.engine import Material, ObjectManipulator
from dexsim.models import MeshObject
from dexsim.render import LightType, Windows

from embodichain.lab.sim.objects import (
    CableObject,
    RigidObject,
    VisualObject,
    RigidObjectGroup,
    DeformableObject,
    SurfaceDeformableObject,
    VolumeDeformableObject,
    Articulation,
    Robot,
    Light,
    RigidConstraint,
)
from embodichain.lab.sim.objects.backends.newton import _requires_mujoco_reset
from embodichain.lab.sim.objects.backends.scene import (
    _reset_mujoco_articulations,
    _write_mujoco_articulations,
)
from embodichain.lab.sim.objects.gizmo import Gizmo, GizmoCfg
from embodichain.lab.sim.sensors import (
    SensorCfg,
    BaseSensor,
    Camera,
    CameraCfg,
    StereoCamera,
    StereoCameraCfg,
    ContactSensor,
    SensorContext,
)
from embodichain.lab.sim.sensors import _builtin_sensor_factories
from embodichain.lab.sim.sensors.attachment import (
    _qualify_robot_mount,
    _resolve_link,
    resolve_parent_nodes,
)
from embodichain.lab.sim.sensors._camera_group_pool import _CameraGroupPool
from embodichain.lab.sim.sensors.registry import _resolve_sensor_factory
from embodichain.lab.sim.cfg import (
    CableObjectCfg,
    RenderCfg,
    PhysicsBackendCfg,
    GPUMemoryCfg,
    DefaultPhysicsCfg,
    NewtonPhysicsCfg,
    validate_physics_cfg,
    MarkerCfg,
    WindowRecordCfg,
    WindowCaptureCfg,
    WindowCameraPoseCfg,
    LightCfg,
    RigidObjectCfg,
    RigidBodyPhysicsCfg,
    VisualObjectCfg,
    UsdSourceCfg,
    UsdImportCfg,
    DeformableObjectCfg,
    DeformableAttachmentCfg,
    ParticleCurveDriveCfg,
    ParticleSeamReleaseCfg,
    MaterialPointModelCfg,
    SurfaceDeformableObjectCfg,
    VolumeDeformableObjectCfg,
    RigidObjectGroupCfg,
    ArticulationCfg,
    ArticulationRootPropertiesCfg,
    RobotCfg,
    RobotPresetCfg,
    RigidConstraintCfg,
)
from embodichain.lab.sim.physics import make_physics_backend
from embodichain.lab.sim.cfg.rendering import _renderer_name
from embodichain.lab.sim.cfg.source import _asset_file_path
from embodichain.lab.sim.spawn.descriptors import (
    cable_desc_from_cfg,
    articulation_desc_from_cfg,
    configure_articulation_desc,
    rigid_desc_from_cfg,
    _resolve_rigid_physics,
    _compile_default_collision,
    _compile_newton_collision,
    visual_desc_from_cfg,
    surface_deformable_desc_from_cfg,
    volume_deformable_desc_from_cfg,
)
from embodichain.lab.sim.spawn.usd import (
    _has_native_gaussian_renders,
    _source_visual_elements,
    _load_usd_articulation,
    rigid_desc_from_usd,
    visual_desc_from_usd,
)
from embodichain.lab.sim.spawn.usd_result import UsdImportResult
from embodichain.lab.sim.spawn.scene import SpawnScene
from embodichain.lab.sim import VisualMaterial, VisualMaterialCfg
from embodichain.lab.sim.material import _material_desc_from_cfg
from embodichain.lab.sim.profiler import Profiler, ProfilerCfg
from embodichain.lab.visualization.cfg import VisualizationCfg
from embodichain.lab.visualization.markers import MarkerGroup, MarkerGroupCfg
from embodichain.lab.visualization.markers._native import NativeMarkerRenderer
from embodichain.utils import configclass, logger
from embodichain.utils.math import (
    look_at_to_pose,
    matrix_from_quat,
    quat_wxyz_to_xyzw,
)

if TYPE_CHECKING:
    from embodichain.lab.gs_world.gaussian import GaussianRenderer
    from embodichain.lab.gs_world.gaussian_types import GaussianTarget
    from dexsim.spawn import GeometryDesc, NewtonCollisionDesc
    from dexsim.engine import PhysicsScene
    from dexsim.engine.newton_physics import (
        ParticleCurveDriveControl,
        ParticleSeamReleaseControl,
    )
    from embodichain.lab.visualization._web_viewer import _WebViewer
    from dexsim.scene import Scene
    from dexsim.interaction import EntityGizmoConfig, EntityGizmoManipulator
    from embodichain.lab.visualization import (
        RuntimeHealth,
        RuntimeStats,
        SceneManifest,
        SceneOverlays,
        MeshMarkerOverlay,
        VisualizationRuntime,
    )

__all__ = [
    "SimulationManager",
    "SimulationManagerCfg",
    "get_physics_scene",
    "SIM_CACHE_DIR",
    "MATERIAL_CACHE_DIR",
    "CONVEX_DECOMP_DIR",
    "REACHABLE_XPOS_DIR",
]


@contextmanager
def _temporary_warp_kernel_log_suppression(
    physics_cfg: PhysicsBackendCfg,
) -> Iterator[None]:
    """Temporarily suppress informational Warp logs for Newton operations."""
    if not (
        isinstance(physics_cfg, NewtonPhysicsCfg)
        and physics_cfg.suppress_warp_kernel_logs
    ):
        yield
        return

    previous_log_level = wp.config.log_level
    try:
        # Warp emits its startup banner and module-load timers at INFO level.
        # Keep warnings and errors visible.
        wp.config.log_level = wp.LOG_WARNING
        yield
    finally:
        wp.config.log_level = previous_log_level


def _initialize_warp_runtime(physics_cfg: PhysicsBackendCfg) -> None:
    """Initialize Warp while honoring Newton startup-log suppression."""
    with _temporary_warp_kernel_log_suppression(physics_cfg):
        wp.init()


from embodichain.lab.sim.diff.gaussian_capture import (
    GaussianCaptureBinding,
    GaussianPoseBinding,
    _GaussianTargetRecord,
)

# Deformable objects are Newton particle sets. The Default implementation is
# deliberately absent so stale soft/cloth configurations fail at declaration.
_DEFORMABLE_BACKEND_IMPLEMENTATIONS = {
    "default": {},
    "newton": {
        "volume": (
            VolumeDeformableObjectCfg,
            VolumeDeformableObject,
            volume_deformable_desc_from_cfg,
            "soft_object",
        ),
        "surface": (
            SurfaceDeformableObjectCfg,
            SurfaceDeformableObject,
            surface_deformable_desc_from_cfg,
            "cloth_object",
        ),
    },
}


@configclass
class SimulationManagerCfg:
    """Configure the simulation world, physics, rendering and visualization.

    Pass ``num_envs`` and all subsequent parameters by keyword. Native engine
    thread settings are managed internally.
    """

    def __init__(
        self,
        width: int = 1920,
        height: int = 1080,
        headless: bool = False,
        render_cfg: RenderCfg | None = None,
        gpu_id: int = 0,
        *,
        num_envs: int = 1,
        arena_space: float = 5.0,
        enable_entity_gizmo: bool = True,
        robot_ik_gizmo: GizmoCfg | dict | None = GizmoCfg(),
        physics_dt: float | None = None,
        device: str | torch.device | None = None,
        physics_cfg: PhysicsBackendCfg | None = None,
        sim_device: str | torch.device | None = None,
        physics_config: PhysicsBackendCfg | None = None,
        gpu_memory_config: GPUMemoryCfg | None = None,
        profiler: ProfilerCfg | None = None,
        visualization: VisualizationCfg | None = None,
        window_record: WindowRecordCfg | None = None,
        window_camera_pose: WindowCameraPoseCfg | None = None,
        window_capture: WindowCaptureCfg | Mapping[str, object] | None = None,
        startup_summary: Literal["compact", "full", "off"] = "compact",
        dexsim_startup_info: bool = False,
        scene_node_capacity: int | None = None,
        enable_ground_plane: bool = True,
        ground_plane_attrs: RigidBodyPhysicsCfg | None = None,
        web: bool = False,
        arena_collision_policy: Literal["isolated", "shared"] = "isolated",
    ) -> None:
        if not isinstance(enable_ground_plane, bool):
            raise TypeError("enable_ground_plane must be boolean")
        self.startup_summary = startup_summary
        self.dexsim_startup_info = dexsim_startup_info
        self.scene_node_capacity = scene_node_capacity
        self.enable_ground_plane = enable_ground_plane
        self.ground_plane_attrs = ground_plane_attrs
        self.width = width
        self.height = height
        self.headless = headless
        self.web = web
        self.render_cfg = RenderCfg() if render_cfg is None else render_cfg
        self.gpu_id = gpu_id
        self.num_envs = num_envs
        self.arena_space = arena_space
        self.arena_collision_policy = arena_collision_policy
        self.enable_entity_gizmo = enable_entity_gizmo
        self.robot_ik_gizmo = deepcopy(robot_ik_gizmo)
        if physics_cfg is None:
            physics_cfg = (
                DefaultPhysicsCfg() if physics_config is None else physics_config
            )
        self.physics_cfg = physics_cfg
        if gpu_memory_config is not None:
            if not isinstance(self.physics_cfg, DefaultPhysicsCfg):
                logger.log_error(
                    "gpu_memory_config is only supported by the default physics backend.",
                    ValueError,
                )
            self.physics_cfg.gpu_memory = gpu_memory_config
        self.profiler = profiler
        self.visualization = (
            VisualizationCfg() if visualization is None else visualization
        )
        self.window_record = (
            WindowRecordCfg() if window_record is None else window_record
        )
        if isinstance(window_capture, Mapping):
            window_capture = WindowCaptureCfg(**window_capture)
        if window_capture is not None and not isinstance(
            window_capture, WindowCaptureCfg
        ):
            raise TypeError("window_capture must be a WindowCaptureCfg or mapping.")
        self.window_capture = (
            WindowCaptureCfg() if window_capture is None else window_capture
        )
        self.window_camera_pose = (
            WindowCameraPoseCfg() if window_camera_pose is None else window_camera_pose
        )
        if physics_dt is not None:
            self.physics_cfg.physics_dt = physics_dt
        # ``None`` is an omission sentinel, not a request for the generic
        # PhysicsBackendCfg default.  Leave the concrete config untouched so
        # NewtonPhysicsCfg's CUDA default remains authoritative.  A non-None
        # value is an intentional runtime override and is applied uniformly.
        runtime_device = device if device is not None else sim_device
        if runtime_device is not None:
            self.physics_cfg.device = runtime_device

        self.__post_init__()

    width: int = 1920
    """The width of the simulation window."""

    startup_summary: Literal["compact", "full", "off"] = "compact"
    """Startup detail. ``off`` disables terminal and Web initialization tables."""

    dexsim_startup_info: bool = False
    """Show DexSim's native startup information in addition to our summary.

    Warnings and errors remain visible regardless of this setting. Requires
    a DexSim build exposing ``WorldConfig.log_startup_info``.
    """

    scene_node_capacity: int | None = None
    """Maximum scene nodes, or None to retain the DexSim World default.

    Large batches of articulated robots may require more nodes than the
    default 65,536. NoRender caps larger native-renderer reservations at its
    131,071-node limit while retaining the authored capacity in this config.
    Physical scene replication must fit the effective capacity. This changes
    allocation capacity, not physics settings.
    """

    height: int = 1080
    """The height of the simulation window."""

    headless: bool = False
    """Whether to run without an automatically opened native window.

    Browser backends force this to ``True`` and exclude the native window.
    ``dexsim-web`` uses a separate native observation camera; Viser exports
    scene snapshots to its own browser renderer.
    """

    web: bool = False
    """Present the native scene in a browser instead of a local window."""

    enable_entity_gizmo: bool = True
    """Enable native object interaction when the first native window opens.

    Headless and Viser simulations do not automatically create native gizmos.
    Explicit runtime enable/disable calls take precedence over this default;
    reopening a window preserves the current DexSim controller state.
    Robot IK interaction is controlled separately by ``robot_ik_gizmo``.
    """

    robot_ik_gizmo: GizmoCfg | None = field(default_factory=GizmoCfg)
    """Automatically register robot parts with configured IK chain/TCP metadata.

    Native controls activate on the first I press; Viser creates its IK solver
    on the first drag and requires ``visualization.allow_commands``. Pure
    headless and multi-environment simulations do not register controls.
    Defaults to DexSim IK. Use ``GizmoCfg(ik_solver="embodichain")`` to reuse
    configured solvers such as Pink, or ``None`` to disable automatic setup.
    ``GizmoCfg(ik_start_enabled=True)`` explicitly activates native controls on
    their first update with an open window, without waiting for I.
    """

    render_cfg: RenderCfg = field(default_factory=RenderCfg)
    """The rendering configuration parameters."""

    gpu_id: int = 0
    """The gpu index that the simulation engine will be used. 
    
    Note: it will affect the gpu physics device if using gpu physics.
    """

    num_envs: int = 1
    """The number of parallel environments (arenas) to simulate."""

    enable_ground_plane: bool = True
    """Whether to declare the shared static ground at world Z=0."""

    ground_plane_attrs: RigidBodyPhysicsCfg | None = None
    """Optional contact/material settings for the shared ground.

    ``None`` retains the established default material. Explicit settings use
    the normal rigid-body descriptor compiler; mass values are ignored because
    the ground is static. Disable the ground for contact-isolation experiments.
    """

    arena_space: float = 5.0
    """The distance between each arena when building multiple arenas."""

    arena_collision_policy: Literal["isolated", "shared"] = "isolated"
    """DexSim replication policy. Shared preserves the scene's collision groups."""

    physics_cfg: PhysicsBackendCfg = field(default_factory=DefaultPhysicsCfg)
    """Physics backend configuration (type selects default vs Newton backend).

    The concrete config owns the default device: Default uses ``cpu`` and
    Newton uses ``cuda:0``.  The constructor's optional ``device``/``sim_device``
    arguments are applied only when explicitly provided.
    """

    profiler: ProfilerCfg | None = None
    """Optional simulation profiler. ``None`` disables profiling.

    Standalone calls to :meth:`SimulationManager.update` are recorded below a
    ``sim_update`` root. When the manager is owned by an environment, the same
    profiler instance composes with the environment's step/reset hierarchy.
    """

    window_record: WindowRecordCfg = field(default_factory=WindowRecordCfg)
    """Viewer window recording settings (hotkey, paths, FPS, memory budget)."""

    window_camera_pose: WindowCameraPoseCfg = field(default_factory=WindowCameraPoseCfg)
    """Interactive viewer camera-pose printing settings."""

    window_capture: WindowCaptureCfg = field(default_factory=WindowCaptureCfg)
    """Single-frame native viewer capture settings (hotkey and output path)."""

    visualization: VisualizationCfg = field(default_factory=VisualizationCfg)
    """Live browser visualization settings."""

    def __post_init__(self) -> None:
        """Validate physics and apply visualization-dependent defaults."""
        if not isinstance(self.enable_ground_plane, bool):
            raise TypeError("enable_ground_plane must be a boolean.")
        if self.startup_summary not in ("compact", "full", "off"):
            raise ValueError("startup_summary must be 'compact', 'full', or 'off'.")
        if self.arena_collision_policy not in ("isolated", "shared"):
            raise ValueError("arena_collision_policy must be 'isolated' or 'shared'.")
        validate_physics_cfg(self.physics_cfg)
        if isinstance(self.robot_ik_gizmo, dict):
            self.robot_ik_gizmo = GizmoCfg(**self.robot_ik_gizmo)
        if self.robot_ik_gizmo is not None and not isinstance(
            self.robot_ik_gizmo, GizmoCfg
        ):
            raise TypeError("robot_ik_gizmo must be a GizmoCfg, mapping, or None.")
        if self.web:
            if self.visualization.backend == "viser":
                raise ValueError("web and Viser are mutually exclusive.")
            self.visualization.backend = "dexsim-web"
        self.web = self.visualization.backend == "dexsim-web"
        if self.visualization.backend != "none":
            self.headless = True
        if self.web and self.render_cfg.renderer == "no-render":
            raise ValueError("web requires a native renderer.")

    @property
    def physics_dt(self) -> float:
        """The time step for the physics simulation."""
        return self.physics_cfg.physics_dt

    @physics_dt.setter
    def physics_dt(self, value: float) -> None:
        self.physics_cfg.physics_dt = value

    @property
    def device(self) -> str | torch.device:
        """The device for the physics simulation."""
        return self.physics_cfg.device

    @device.setter
    def device(self, value: str | torch.device) -> None:
        self.physics_cfg.device = value

    @property
    def sim_device(self) -> str | torch.device:
        """Legacy alias for :attr:`device`."""
        return self.device

    @sim_device.setter
    def sim_device(self, value: str | torch.device) -> None:
        self.device = value

    @property
    def physics_config(self) -> PhysicsBackendCfg:
        """Legacy alias for :attr:`physics_cfg`."""
        return self.physics_cfg

    @physics_config.setter
    def physics_config(self, value: PhysicsBackendCfg) -> None:
        validate_physics_cfg(value)
        self.physics_cfg = value

    @property
    def gpu_memory_config(self) -> GPUMemoryCfg | None:
        """Legacy alias for the default backend GPU-memory configuration."""
        if not isinstance(self.physics_cfg, DefaultPhysicsCfg):
            return None
        return self.physics_cfg.gpu_memory

    @gpu_memory_config.setter
    def gpu_memory_config(self, value: GPUMemoryCfg) -> None:
        if not isinstance(self.physics_cfg, DefaultPhysicsCfg):
            raise AttributeError(
                "gpu_memory_config is unavailable for the Newton physics backend."
            )
        self.physics_cfg.gpu_memory = value


@dataclass
class _WindowRecordState:
    """Internal state for simulation recording."""

    time_step: float
    max_memory_bytes: int
    output_dir: str
    video_name: str
    save_kwargs: dict[str, object]
    record_camera: object | None = None
    pose_provider: Callable[[], np.ndarray] | None = None
    fixed_pose: np.ndarray | None = None
    frames: list[np.ndarray] = field(default_factory=list)
    current_memory_bytes: int = 0
    last_capture_time: float = field(default_factory=time.time)
    accumulated_sim_time: float = 0.0
    capture_from_sim_update: bool = False
    task_status: int = TASK_RETURN.TASK_LOOP
    loop_handle: object | None = None


@dataclass(frozen=True)
class _AxisMarkerGroup:
    """Native axis handles and their backend-neutral display dimensions."""

    handles: tuple[MeshObject, ...]
    arena_index: int
    axis_length: float
    axis_radius: float


class SimulationManager:
    r"""Global Embodied AI simulation manager.

    This class is used to manage the global simulation environment and simulated assets.
        - assets loading, creation, modification and deletion.
            - assets include rigid objects, soft objects, articulations, robots, sensors and lights.
        - manager the scenes and the simulation environment.
            - parallel scenes simulation on both CPU and GPU.
            - create and setup the rendering related settings, eg. environment map, lighting, materials, etc.
            - physics simulation management, including time steps and explicit stepping.
            - interactive control via gizmo and window callbacks events.

    Args:
        sim_config (SimulationManagerCfg, optional): simulation configuration. Defaults to SimulationManagerCfg().
        defer_startup_summary: Let an owning environment emit one combined table
            after task and manager initialization. Standalone callers keep False.
        requires_native_renderer: Predeclared native render demand. False permits
            auto to select NoRender; None preserves standalone GPU selection.
            Windows, Viser, forced synchronization and renderer overrides retain
            precedence. The renderer is fixed before the World is constructed.
    """

    _instances = {}
    # World cleanup does not reset DexSim's process-wide renderer.
    _initialized_process_renderer = False
    _unified_process_request: dexsim.WorldConfig | None = None
    # DexSim NoRender uses the 17-bit EntityManager node allocator.
    _NO_RENDER_SCENE_NODE_CAPACITY = 131071

    _registry_lock = threading.RLock()
    _closed = False
    _DEFAULT_PLANE_GIZMO_TARGET_ID = (1 << 64) - 1

    # Compatibility overrides for pre-registry factories. New extensions use
    # register_sensor()/embodichain.sensors, shared with SensorCfg.from_dict().
    SUPPORTED_SENSOR_TYPES = dict(_builtin_sensor_factories)

    def __new__(
        cls,
        sim_config: SimulationManagerCfg = SimulationManagerCfg(),
        *,
        defer_startup_summary: bool = False,
        requires_native_renderer: bool | None = None,
    ) -> SimulationManager:
        """Reserve a unique slot before native construction starts."""
        instance = super().__new__(cls)
        instance.sim_config = sim_config
        instance._is_constructed = False
        instance._closed = False
        instance._entered = False
        instance._close_error: BaseException | None = None
        instance._close_lock = threading.RLock()
        with cls._registry_lock:
            n_instance = 0
            while n_instance in cls._instances:
                n_instance += 1
            instance.instance_id = n_instance
            cls._instances[n_instance] = instance
        return instance

    def __init__(
        self,
        sim_config: SimulationManagerCfg = SimulationManagerCfg(),
        *,
        defer_startup_summary: bool = False,
        requires_native_renderer: bool | None = None,
    ) -> None:
        """Construct the simulation World with a fixed renderer selection.

        Construction rolls back its own resources on failure, including when
        used as a context manager. Other managers remain live.

        Args:
            sim_config: Simulation, physics and rendering configuration.
            defer_startup_summary: Let the owning environment emit the summary.
            requires_native_renderer: Predeclared render demand. ``False`` allows
                auto to select NoRender when there are no window, browser or
                forced-sync consumers. ``None`` preserves standalone GPU-based
                selection. Explicit and global renderer overrides take precedence.
        """
        try:
            self._initialize_simulation(
                sim_config,
                defer_startup_summary=defer_startup_summary,
                requires_native_renderer=requires_native_renderer,
            )
        except BaseException as error:
            # __exit__ cannot run if construction itself fails.
            if getattr(self, "_world", None) is None:
                self._unregister()
            else:
                self._close_after_failure(error)
            raise

    def _unregister(self) -> None:
        with self._registry_lock:
            if SimulationManager._instances.get(self.instance_id) is self:
                SimulationManager.reset(self.instance_id)

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("SimulationManager is closing or already closed.")

    def __enter__(self) -> SimulationManager:
        """Return this manager for a single, non-reentrant ownership scope."""
        with self._close_lock:
            self._require_open()
            if self._entered:
                raise RuntimeError("SimulationManager is already in a context.")
            self._entered = True
            return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close on success, failure or interruption without suppressing errors."""
        if exc_value is None:
            self.close()
        else:
            self._close_after_failure(exc_value)

    def _close_after_failure(self, error: BaseException) -> None:
        if self._close_error is error:
            return
        _clear_failure_frames(error)
        try:
            self.close()
        except BaseException as cleanup_error:
            if cleanup_error is not error:
                error.add_note(f"Simulation cleanup also failed: {cleanup_error!r}")

    def _initialize_simulation(
        self,
        sim_config: SimulationManagerCfg,
        *,
        defer_startup_summary: bool,
        requires_native_renderer: bool | None,
    ) -> None:
        """Initialize resources with teardown state ready before native allocation."""
        self._world: dexsim.World | None = None
        self._env = None
        self._spawn_scene: SpawnScene | None = None
        self._window_record_state: _WindowRecordState | None = None
        self._window_record_save_threads: list[threading.Thread] = []
        self._window_capture_requests: queue.SimpleQueue[
            tuple[ObjectManipulator, Path]
        ] = queue.SimpleQueue()
        self._visualization_runtime = None
        self._web_viewer = None
        self._web_viewer_stopped = False
        self._web_camera_group = None
        self._arenas: list[dexsim.environment.Arena] = []
        self._gizmos: dict[str, object] = {}
        self._markers: dict[str, _AxisMarkerGroup] = {}
        self._constraints: dict[str, RigidConstraint] = {}
        self._has_deformable_runtime_control = False
        self._deformable_controls: dict[
            str, tuple[ParticleCurveDriveControl | ParticleSeamReleaseControl, ...]
        ] = {}
        self._fluid_objects: dict[str, FluidObject] = {}
        self._visual_materials: dict[str, VisualMaterial] = {}
        self._texture_cache: dict[str, torch.Tensor | list[torch.Tensor]] = {}

        self._defer_startup_summary = defer_startup_summary
        self._requires_native_renderer = requires_native_renderer
        self._renderer_selection_reason: str | None = None
        self._startup_summary_logged = False
        self._scene_summary_logged = False
        self._requested_renderer = sim_config.render_cfg.renderer
        solver_cfg = getattr(sim_config.physics_cfg, "solver_cfg", None)
        self._requested_solver = str(
            solver_cfg.get("solver_type", solver_cfg.get("class_type", "dexuni"))
            if isinstance(solver_cfg, Mapping)
            else getattr(solver_cfg, "solver_type", "dexuni")
        )
        # Cache paths
        self._sim_cache_dir = SIM_CACHE_DIR
        self._material_cache_dir = MATERIAL_CACHE_DIR
        self._convex_decomp_dir = CONVEX_DECOMP_DIR
        self._reachable_xpos_dir = REACHABLE_XPOS_DIR

        # Setup cache file path.
        for path in [
            self._sim_cache_dir,
            self._material_cache_dir,
            self._convex_decomp_dir,
            self._reachable_xpos_dir,
        ]:
            os.makedirs(path, exist_ok=True)

        sim_config.__post_init__()
        self.sim_config = sim_config
        self.device = torch.device("cpu")

        # Initialize physics backend (selected by the type of physics_cfg).
        # The backend is held as an instance member; SimulationManager delegates
        # all backend-specific lifecycle/scene/capability logic to it instead of
        # branching on a backend name throughout the manager.
        self.physics = make_physics_backend(sim_config.physics_cfg, self)

        world_config = self._convert_sim_config(sim_config)
        self._world_config = world_config
        self.profiler = Profiler(sim_config.profiler, self.device)

        # Initialize Warp before creating the world. For Newton, honor the
        # configured startup/kernel-log suppression from the very first init.
        _initialize_warp_runtime(sim_config.physics_cfg)
        self._render_device_name: str | None = None
        if sim_config.startup_summary != "off":
            # Warp already enumerated these devices during initialization. Read
            # its cached names instead of lazily initializing PyTorch CUDA just
            # to print diagnostics for CPU-physics/explicit-renderer programs.
            for render_device in wp.get_cuda_devices():
                if render_device.ordinal == sim_config.gpu_id:
                    self._render_device_name = render_device.name
                    break
        self._world = dexsim.World(world_config)
        SimulationManager._initialized_process_renderer = True
        if (
            world_config.renderer == getattr(Renderer, "UNIFIED", None)
            and SimulationManager._unified_process_request is None
        ):
            # The native getter may report hardware reconstruction fallbacks.
            SimulationManager._unified_process_request = world_config
        # The caller owns physics time, including while the scene is assembled.
        self._world.set_manual_update(True)

        self._window: Windows | None = None
        self._auto_entity_gizmo_pending = sim_config.enable_entity_gizmo
        self._window_record_camera: object | None = None
        wr = sim_config.window_record
        self._window_record_hotkey_cfg: dict[str, object] | None = (
            {
                "save_path": wr.save_path,
                "fps": wr.fps,
                "max_memory": wr.max_memory,
                "video_prefix": wr.video_prefix,
            }
            if wr.enable_hotkey
            else None
        )
        self._window_record_input_control: ObjectManipulator | None = None
        self._window_capture_camera: object | None = None
        wc = sim_config.window_capture
        self._window_capture_hotkey_cfg: dict[str, object] | None = (
            {
                "save_path": wc.save_path,
                "image_prefix": wc.image_prefix,
                "hotkey": wc.hotkey,
            }
            if wc.enable_hotkey
            else None
        )
        self._window_capture_input_control: ObjectManipulator | None = None
        wcp = sim_config.window_camera_pose
        self._window_camera_pose_hotkey_cfg: dict[str, object] | None = (
            {"convert_to_look_at": wcp.convert_to_look_at}
            if wcp.enable_hotkey
            else None
        )
        self._window_camera_pose_input_control: ObjectManipulator | None = None

        self._world.set_delta_time(sim_config.physics_cfg.physics_dt)
        self._world.show_coordinate_axis(False)

        # Activate the physics backend now that the dexsim World exists.
        self.physics.activate(sim_config)

        # activate physics
        self.enable_physics(True)

        self._env = self._world.get_env()

        # gizmo management
        self._disabled_robot_gizmos: set[str] = set()
        # ``(uid, control_part)`` of the Gizmo currently owned by the Viser
        # click-to-pick feature, or ``None``. Only one picker Gizmo is kept at a
        # time and user-created Gizmos are never touched.
        self._picker_gizmo: tuple[str, str | None] | None = None

        self._visual_objects: dict[str, VisualObject] = {}

        # marker management
        self._marker_groups: dict[str, MarkerGroup] = {}
        self._native_markers: NativeMarkerRenderer | None = None

        self._rigid_objects: Dict[str, RigidObject] = dict()
        self._rigid_object_groups: Dict[str, RigidObjectGroup] = dict()
        self._deformable_objects: Dict[str, DeformableObject] = dict()
        self._cable_objects: dict[str, CableObject] = {}
        self._articulations: Dict[str, Articulation] = dict()
        self._robots: Dict[str, Robot] = dict()

        self._sensors: Dict[str, BaseSensor] = dict()
        self._camera_group_pool = _CameraGroupPool(sim_config.num_envs)
        self._lights: Dict[str, Light] = dict()

        self._spawn_scene = SpawnScene(
            self._world,
            num_envs=sim_config.num_envs,
            spacing=(sim_config.arena_space, sim_config.arena_space, 0.0),
            renderer=sim_config.render_cfg.renderer,
            collision_policy=sim_config.arena_collision_policy,
        )
        self._arenas = list(self._spawn_scene.builder.prepare_arenas())
        self._prepared_spawn_topology_revision = -1
        self._ready_spawn_topology_revision = -1
        self._synced_spawn_render_topology_revision = -1
        self._camera_attachment_topology_revision = -1
        self._render_state_published: bool | None = None
        self._render_updates_flushed = False
        self._pending_record_dt = 0.0

        self._visualization_overlays: SceneOverlays | None = None
        self._visualization_topology_revision = 0
        self._visualization_manifest_topology_revision = -1
        self._visualization_sim_step = 0
        self._visualization_sim_time = 0.0
        self._visualization_error_reported = False

        # The plane material and visibility are authored before declaration so
        # both eager Default loading and deferred Newton loading see them.
        self._spawn_default_plane_visibility = True
        self._spawn_default_plane_material = None
        self._default_plane = None
        if self.has_native_renderer:
            self._init_sim_resources()
            self.set_default_background()
        if sim_config.enable_ground_plane:
            self._declare_spawn_default_plane()
        if self.has_native_renderer:
            self.set_default_global_lighting()

        # SpawnScene has already prepared the configured Arenas. Start the
        # optional browser runtime after default resources are declared.
        self.start_visualization()
        if sim_config.headless is False:
            self._window = self._world.get_windows()
            self.is_window_opened = self._window is not None
            self._enable_default_entity_gizmo()
            self._register_default_window_controls()

        self._is_constructed = True
        if not self._defer_startup_summary:
            self._log_startup_summary()

    def _log_startup_summary(self) -> None:
        """Emit the engine snapshot once, after successful construction."""
        if self.sim_config.startup_summary == "off" or self._startup_summary_logged:
            return
        from ._startup_summary import format_summary, simulation_rows

        logger.log_info(
            format_summary("Simulation initialized", simulation_rows(self)),
            prefix=False,
        )
        self._startup_summary_logged = True

    def _log_scene_summary(self) -> None:
        """Emit the first usable scene snapshot, never a partial prepare."""
        if (
            not getattr(self, "_is_constructed", False)
            or getattr(self, "_defer_startup_summary", True)
            or getattr(self, "_scene_summary_logged", True)
            or self.sim_config.startup_summary == "off"
            or self.spawn_result is None
        ):
            return
        from ._startup_summary import format_summary, scene_is_ready, scene_rows

        if not scene_is_ready(self):
            return
        if (
            self.physics.name == "newton"
            and self.physics.cuda_graph_status == "pending"
        ):
            return

        logger.log_info(format_summary("Scene ready", scene_rows(self)), prefix=False)
        self._scene_summary_logged = True

    @classmethod
    def get_instance(cls, instance_id: int = 0) -> SimulationManager:
        """Get the instance of SimulationManager by id.

        Args:
            instance_id (int): The instance id. Defaults to 0.

        Returns:
            SimulationManager: The instance.

        Raises:
            RuntimeError: If the instance has not been created yet.
        """
        if instance_id not in cls._instances:
            logger.log_error(
                f"SimulationManager (id={instance_id}) has not been instantiated yet. "
                f"Create an instance first using SimulationManager(sim_config, instance_id={instance_id})."
            )
        return cls._instances[instance_id]

    @classmethod
    def get_instance_num(cls) -> int:
        """Get the number of instantiated SimulationManager instances.

        Returns:
            int: The number of instances.
        """
        return len(cls._instances)

    @classmethod
    def reset(cls, instance_id: int = 0) -> None:
        """Reset the instance.

        This allows creating a new instance with different configuration.
        """
        with cls._registry_lock:
            if instance_id in cls._instances:
                logger.log_debug(f"Resetting SimulationManager instance {instance_id}.")
                del cls._instances[instance_id]

    @classmethod
    def is_instantiated(cls, instance_id: int = 0) -> bool:
        """Check if the instance has been created.

        Returns:
            bool: True if the instance exists, False otherwise.
        """
        return instance_id in cls._instances

    @classmethod
    def set_default_renderer(cls, renderer: str = "auto", gpu_id: int = 0) -> str:
        """Set the global default renderer used by new simulations.

        This updates :data:`embodichain.lab.sim.cfg.DEFAULT_RENDERER`, which is
        consulted by :func:`embodichain.lab.sim.utility.render_utils.select_default_renderer`
        when ``render_cfg.renderer="auto"`` is resolved during :class:`SimulationManager`
        construction.

        Args:
            renderer: The renderer to set. One of ``"auto"``, ``"hybrid"``,
                ``"fast-rt"``, or ``"rt"``. When ``"auto"``, the renderer is
                resolved immediately from the detected GPU via
                :func:`embodichain.lab.sim.utility.render_utils.select_default_renderer`.
            gpu_id: The CUDA device index to query when ``renderer="auto"``.

        Returns:
            The resolved renderer name that was set as the default.
        """
        from embodichain.lab.sim import cfg
        from embodichain.lab.sim.utility.render_utils import select_default_renderer

        valid = {"auto", "no-render", "hybrid", "fast-rt", "rt"}
        if renderer not in valid:
            logger.log_error(
                f"Invalid renderer '{renderer}'. Must be one of {sorted(valid)}."
            )

        if renderer == "auto":
            # Force auto-detection regardless of any previously forced default.
            cfg.DEFAULT_RENDERER = "auto"
            resolved = select_default_renderer(gpu_id)
        else:
            resolved = renderer

        cfg.DEFAULT_RENDERER = resolved
        logger.log_info(f"Default renderer set to '{resolved}'.")
        return resolved

    @property
    def has_native_renderer(self) -> bool:
        """Whether the World owns a native renderer and visual resources."""
        return self.sim_config.render_cfg.renderer != "no-render"

    def _require_native_renderer(self, operation: str) -> None:
        if not self.has_native_renderer:
            raise RuntimeError(
                f"{operation} requires a native renderer; the World uses no-render. "
                "Explicitly select renderer='hybrid', 'fast-rt', or 'rt' before "
                "construction, or override BaseEnv._requires_native_renderer() "
                "to reserve rendering for custom cameras."
            )

    @cached_property
    def num_envs(self) -> int:
        """Get the number of arenas in the simulation.

        Returns:
            int: number of arenas.
        """
        return self.sim_config.num_envs

    @property
    def spawn_result(self) -> "Scene | None":
        """Return the finalized Scene, or ``None`` before first prepare."""
        spawn_scene = getattr(self, "_spawn_scene", None)
        if spawn_scene is None or not spawn_scene.builder.is_finalized:
            return None
        return spawn_scene.builder.result

    @property
    def physics_step_index(self) -> int:
        """Number of physics substeps completed through :meth:`update`.

        The counter advances before the substep observer, with or without
        rendering. Observation reads, topology rebuilds and selected resets
        leave it unchanged; it is independent of the backend's resettable clock.

        Returns:
            Monotonic completed-substep count for this manager's lifetime.
        """
        return self._visualization_sim_step

    @property
    def is_use_gpu_physics(self) -> bool:
        """Whether the active physics backend is running on GPU."""
        return self.device.type == "cuda"

    @property
    def physics_backend(self) -> str:
        """Return the active physics backend name."""
        return self.physics.name

    @property
    def is_default_backend(self) -> bool:
        """Whether the Default physics backend is active."""
        return self.physics.name == "default"

    @property
    def is_newton_backend(self) -> bool:
        """Whether the Newton physics backend is active."""
        return self.physics.name == "newton"

    @property
    def _active_newton_solver_type(self) -> str | None:
        """Return the active backend's resolved solver type, when available."""
        return self.physics.solver_type if self.is_newton_backend else None

    @property
    def newton_manager(self):
        """Compatibility accessor for the removed NewtonManager API.

        A non-Newton backend still returns ``None``. The Newton backend raises
        an actionable error because Spawn owns its World-level runtime and no
        independent NewtonManager exists.
        """
        return self.physics.newton_manager

    @property
    def differentiable_runtime(self):
        """Return the differentiable facade over the Spawn-owned Newton runtime."""
        runtime = self.physics.differentiable_runtime
        if runtime is None:
            raise RuntimeError(
                f"The {self.physics.name} physics backend does not expose a "
                "differentiable runtime."
            )
        return runtime

    @property
    def is_physics_manually_update(self) -> bool:
        return self._world.is_physics_manually_update()

    @property
    def asset_uids(self) -> List[str]:
        """Get all assets uid in the simulation.

        The assets include lights, sensors, visual objects, robots, rigid objects and articulations.

        Returns:
            List[str]: list of all assets uid.
        """
        uid_list = (
            ["default_plane"]
            if getattr(self.sim_config, "enable_ground_plane", True)
            and not getattr(self, "_ground_plane_removed", False)
            else []
        )
        uid_list.extend(list(self._lights.keys()))
        uid_list.extend(list(self._sensors.keys()))
        uid_list.extend(getattr(self, "_pending_mounted_sensors", {}))
        uid_list.extend(list(self._robots.keys()))
        uid_list.extend(getattr(self, "_visual_objects", {}))
        uid_list.extend(list(self._rigid_objects.keys()))
        uid_list.extend(list(self._rigid_object_groups.keys()))
        uid_list.extend(list(self._deformable_objects.keys()))
        uid_list.extend(list(self._fluid_objects.keys()))
        uid_list.extend(getattr(self, "_cable_objects", {}))
        uid_list.extend(list(self._articulations.keys()))
        return uid_list

    @property
    def visualization_runtime(self) -> VisualizationRuntime | None:
        """Return the active Viser scene runtime, if one has been started."""
        return self._visualization_runtime

    @property
    def visualization_health(self) -> RuntimeHealth:
        """Return current visualization service and client health."""
        from embodichain.lab.visualization import RuntimeHealth

        if getattr(self, "_web_viewer", None) is not None:
            viewer = self._web_viewer
            return RuntimeHealth(
                status="failed" if viewer.error else "ready",
                running=not viewer.closed,
                endpoint=viewer.endpoint,
                client_count=0,  # Native peer count is not exposed by WebApplication.
                published_scene_revision=self._visualization_topology_revision,
                worker_error=viewer.error,
            )
        if self._visualization_runtime is not None:
            return self._visualization_runtime.health
        configured = self.sim_config.visualization.backend != "none"
        return RuntimeHealth(
            status="stopped" if configured else "disabled",
            running=False,
            endpoint=None,
            client_count=0,
            published_scene_revision=0,
        )

    @property
    def visualization_stats(self) -> RuntimeStats | None:
        """Return visualization telemetry, or ``None`` before startup."""
        if self._visualization_runtime is None:
            return None
        return self._visualization_runtime.stats

    @property
    def visualization_overlays(self) -> SceneOverlays | None:
        """Return the overlays included in every Viser scene frame."""
        return self._visualization_overlays

    def set_visualization_overlays(self, overlays: SceneOverlays | None) -> None:
        """Set persistent overlays for automatic Viser captures.

        The overlays remain active across :meth:`update` calls until replaced
        or cleared with ``None``. When Viser is running, the new overlays are
        published immediately.

        Args:
            overlays: Backend-neutral overlays to publish with every frame, or
                ``None`` to clear all persistent overlays.
        """
        self._visualization_overlays = overlays
        if (
            self.sim_config.visualization.backend == "viser"
            and self._visualization_runtime is not None
        ):
            self.capture_visualization_safely(force=True)

    def notify_visualization_topology_changed(self) -> int:
        """Mark scene topology dirty and return its new local revision."""
        self._visualization_topology_revision += 1
        return self._visualization_topology_revision

    def start_visualization(self) -> VisualizationRuntime | None:
        """Start browser presentation without finalizing an empty scene.

        Returns:
            Viser snapshot runtime, or None for native WebRTC/disabled mode.
            WebRTC exposes status through :attr:`visualization_health` and
            pumps requests through :meth:`capture_visualization` on the World
            creator thread. Its listener remains owned by the World.
        """
        if self.sim_config.visualization.backend == "none":
            return None
        if self.sim_config.visualization.backend == "dexsim-web":
            self._web_viewer_stopped = False
            if getattr(self, "_web_viewer", None) is None:
                from embodichain.lab.visualization._web_viewer import _WebViewer

                self._web_viewer = _WebViewer(self)
                self._visualization_error_reported = False
                logger.log_info(
                    f"WebRTC viewer ready at {self._web_viewer.endpoint} "
                    "(native listener binds all IPv4 interfaces; trusted networks only)."
                )
            return None
        visualizable_assets = (
            getattr(self, "_visual_objects", {}),
            getattr(self, "_rigid_objects", {}),
            getattr(self, "_rigid_object_groups", {}),
            getattr(self, "_deformable_objects", {}),
            getattr(self, "_fluid_objects", {}),
            getattr(self, "_cable_objects", {}),
            getattr(self, "_articulations", {}),
            getattr(self, "_robots", {}),
            getattr(self, "_sensors", {}),
        )
        if getattr(self, "_spawn_scene", None) is not None and any(visualizable_assets):
            self.prepare()
        if getattr(self, "is_window_opened", False):
            raise RuntimeError(
                "Cannot start the Viser backend while the native DexSim window "
                "is open. Close the native window before starting Viser."
            )
        if self._visualization_runtime is not None:
            if self._visualization_runtime.is_running:
                return self._visualization_runtime
            self._visualization_runtime.stop()
            self._visualization_runtime = None

        from embodichain.lab.visualization import SceneExporter, VisualizationRuntime

        visualization_cfg = self.sim_config.visualization
        if (
            visualization_cfg.allow_commands
            and visualization_cfg.viser_server.host
            not in {"127.0.0.1", "localhost", "::1"}
        ):
            logger.log_warning(
                "Viser simulation commands are enabled on a non-loopback interface. "
                "Only expose this endpoint behind a trusted, authenticated boundary."
            )
        runtime = VisualizationRuntime(
            SceneExporter(self, visualization_cfg),
            visualization_cfg,
        )
        self._visualization_runtime = runtime
        runtime.start()
        self._visualization_manifest_topology_revision = (
            self._visualization_topology_revision
        )
        self._visualization_error_reported = False
        logger.log_info(f"Viser visualization ready at {runtime.endpoint}")
        before_capture = None
        if (
            getattr(self, "_spawn_scene", None) is not None
            and self.spawn_result is not None
        ):
            before_capture = self._ensure_render_state
        runtime.capture(
            sim_step=self._visualization_sim_step,
            sim_time=self._visualization_sim_time,
            overlays=self._visualization_overlays,
            force=True,
            before_capture=before_capture,
        )
        return runtime

    def refresh_visualization(self) -> SceneManifest | None:
        """Publish current scene topology when Viser is active."""
        if self.sim_config.visualization.backend == "dexsim-web":
            self.capture_visualization(force=True)
            return None
        runtime = self.start_visualization()
        if runtime is None:
            return None
        for _, gizmo in self.get_gizmo_items():
            cancel = getattr(gizmo, "cancel_interaction", None)
            if cancel is not None:
                cancel("viser:")
        manifest = runtime.refresh_scene()
        self._visualization_manifest_topology_revision = (
            self._visualization_topology_revision
        )
        return manifest

    def capture_visualization(
        self,
        force: bool = False,
        *,
        capture_camera_images: bool = True,
    ) -> bool:
        """Capture scene data or pump/render the native WebRTC observation view.

        WebRTC calls belong to the World creator thread and never step physics.
        Call this while simulation is paused to keep application commands live.
        WebRTC consumes existing sensor images without rendering sensors again.

        Args:
            force: Whether to bypass visualization frame-rate limiting.
            capture_camera_images: Whether camera images may be captured.

        Returns:
            Whether scene or camera data was captured.
        """
        if self.sim_config.visualization.backend == "dexsim-web":
            if getattr(self, "_web_viewer_stopped", False):
                return False
            self.start_visualization()
            return self._web_viewer.capture(force=force)
        runtime = self.start_visualization()
        if runtime is None:
            return False
        if (
            self._visualization_manifest_topology_revision
            != self._visualization_topology_revision
        ):
            self.refresh_visualization()
        return runtime.capture(
            sim_step=self._visualization_sim_step,
            sim_time=self._visualization_sim_time,
            overlays=self._visualization_overlays,
            force=force,
            capture_camera_images=capture_camera_images,
            before_capture=self._ensure_render_state,
        )

    def capture_visualization_safely(
        self,
        force: bool = False,
        *,
        capture_camera_images: bool = True,
    ) -> None:
        """Update visualization without allowing failures to stop simulation.

        The first visualization failure is logged and subsequent rendering is
        skipped until restart. Web information requests remain available.

        Args:
            force: Whether to bypass visualization frame-rate limiting.
            capture_camera_images: Whether camera images may be captured.
        """
        if (
            self._visualization_error_reported
            and getattr(self, "_web_viewer", None) is None
        ):
            return
        try:
            self.capture_visualization(
                force=force,
                capture_camera_images=capture_camera_images,
            )
        except Exception as error:
            if not self._visualization_error_reported:
                logger.log_warning(f"Visualization update failed: {error!r}")
                if getattr(self, "_web_viewer", None) is not None:
                    self._web_viewer.error = str(error)
                self._visualization_error_reported = True

    def stop_visualization(self) -> None:
        """Close the visualizer; the native WebRTC listener lives until World teardown."""
        if getattr(self, "_web_viewer", None) is not None:
            recording = getattr(self, "_window_record_state", None)
            if (
                recording is not None
                and recording.pose_provider is None
                and recording.fixed_pose is None
            ):
                self.stop_window_record()
            self._web_viewer.close()
            self._web_viewer = None
            self._web_viewer_stopped = True
            self._window_record_input_control = None
            self._window_camera_pose_input_control = None
        runtime = self._visualization_runtime
        if runtime is None:
            return
        try:
            runtime.stop()
        finally:
            if getattr(self, "_picker_gizmo", None) is not None:
                self._release_picker_gizmo()
            for _, gizmo in self.get_gizmo_items():
                cancel = getattr(gizmo, "cancel_interaction", None)
                if cancel is not None:
                    cancel("viser:")
            self._visualization_runtime = None

    @staticmethod
    def _get_process_renderer() -> str | None:
        """Read the engine configuration, which outlives individual Worlds."""
        renderer = dexsim.get_world_config().renderer
        # Before initialization DexSim reports its default (Hybrid or Unified).
        # NoRender can also identify an externally initialized engine after its
        # Worlds have been released.
        if not (
            SimulationManager._initialized_process_renderer
            or dexsim.get_world_num() > 0
            or renderer == dexsim.types.Renderer.NORENDER
        ):
            return None
        if renderer == getattr(Renderer, "UNIFIED", None):
            return "unified"
        return _renderer_name(renderer)

    def _convert_sim_config(
        self, sim_config: SimulationManagerCfg
    ) -> dexsim.WorldConfig:
        world_config = dexsim.WorldConfig()
        world_config.log_startup_info = sim_config.dexsim_startup_info
        if sim_config.scene_node_capacity is not None:
            world_config.scene_node_capacity = sim_config.scene_node_capacity
        win_config = dexsim.WindowsConfig()
        win_config.width = sim_config.width
        win_config.height = sim_config.height
        # Keep DexSim's native thread mode and pin the CPU budget to one.
        # Leaving cpu_num at zero would auto-size it from the host.
        world_config.cpu_num = 1
        world_config.win_config = win_config
        world_config.open_windows = not sim_config.headless
        self.is_window_opened = not sim_config.headless
        world_config.backend = Backend.VULKAN
        world_config.cache_path = str(self._material_cache_dir)

        if sim_config.visualization.backend == "dexsim-web":
            from embodichain.lab.visualization._web_viewer import (
                _NO_INPUT_CAMERA_NAME,
                _require_webrtc_runtime,
            )

            if not hasattr(dexsim, "WebApplication") or not hasattr(
                world_config, "webrtc_enabled"
            ):
                raise RuntimeError(
                    "dexsim-web requires a WebRTC-enabled DexSim build with WebApplication (8b867e321 or later)."
                )
            if sim_config.render_cfg.renderer == "no-render":
                raise ValueError("dexsim-web requires a native renderer.")
            _require_webrtc_runtime()
            world_config.webrtc_enabled = True
            world_config.webrtc_port = sim_config.visualization.web.port
            world_config.webrtc_input_camera = _NO_INPUT_CAMERA_NAME
            if sim_config.visualization.web.ice is not None:
                world_config.webrtc_ice = sim_config.visualization.web.ice

        process_renderer = SimulationManager._get_process_renderer()
        inherited_pipeline = None
        if process_renderer == "unified":
            inherited_pipeline = SimulationManager._unified_process_request
            if inherited_pipeline is None:
                inherited_pipeline = dexsim.get_world_config()
            process_renderer = _renderer_name(inherited_pipeline.render_pipeline.window)

        if sim_config.render_cfg.renderer == "auto":
            from embodichain.lab.sim import cfg
            from embodichain.lab.sim.utility.render_utils import (
                select_default_renderer,
            )

            if (
                cfg.DEFAULT_RENDERER == "auto"
                and process_renderer is not None
                and process_renderer != "no-render"
            ):
                resolved_renderer = process_renderer
                self._renderer_selection_reason = "reuse process renderer"
            elif (
                cfg.DEFAULT_RENDERER == "auto"
                and sim_config.render_cfg.offscreen_renderer is not None
            ):
                resolved_renderer = sim_config.render_cfg.offscreen_renderer
                self._renderer_selection_reason = "explicit offscreen renderer"
            elif (
                cfg.DEFAULT_RENDERER == "auto"
                and getattr(self, "_requires_native_renderer", None) is False
                and sim_config.headless
                and sim_config.visualization.backend == "none"
                and getattr(sim_config.physics_cfg, "sync_to_renderer", None)
                is not True
            ):
                resolved_renderer = process_renderer or "no-render"
                self._renderer_selection_reason = (
                    "reuse process renderer"
                    if process_renderer
                    else "no native render consumers"
                )
            else:
                resolved_renderer = select_default_renderer(sim_config.gpu_id)
            logger.log_debug(
                f"Auto-selected '{resolved_renderer}' renderer for gpu_id={sim_config.gpu_id}."
            )
            sim_config.render_cfg.renderer = resolved_renderer

        if process_renderer is not None and (
            sim_config.render_cfg.renderer == "no-render"
        ) != (process_renderer == "no-render"):
            raise RuntimeError(
                f"DexSim's process renderer is already '{process_renderer}', but this "
                f"environment requires '{sim_config.render_cfg.renderer}'. Closing a "
                "World does not reset the process renderer. Start a new process to "
                "change renderer. If any environment needs cameras, select a native "
                "renderer before constructing its first World."
            )

        if (
            sim_config.render_cfg.renderer == "no-render"
            and world_config.scene_node_capacity
            > SimulationManager._NO_RENDER_SCENE_NODE_CAPACITY
        ):
            world_config.scene_node_capacity = (
                SimulationManager._NO_RENDER_SCENE_NODE_CAPACITY
            )
            logger.log_debug(
                f"NoRender limits scene node capacity to {world_config.scene_node_capacity}; "
                f"native-renderer reservation was {sim_config.scene_node_capacity}."
            )

        if sim_config.web and sim_config.render_cfg.renderer == "no-render":
            raise ValueError("web requires a native renderer.")
        sim_config.render_cfg.apply_to_dexsim_config(world_config)
        if (
            inherited_pipeline is not None
            and sim_config.render_cfg.renderer == process_renderer
            and sim_config.render_cfg.pipeline_residency is None
            and sim_config.render_cfg.offscreen_renderer is None
        ):
            world_config.renderer = inherited_pipeline.renderer
            world_config.render_pipeline = inherited_pipeline.render_pipeline
            world_config.rt_pipeline_config = inherited_pipeline.rt_pipeline_config
            world_config.dlss_config.dlss_quality = (
                inherited_pipeline.dlss_config.dlss_quality
            )
        if sim_config.render_cfg.renderer == "no-render":
            if not sim_config.headless:
                raise ValueError("renderer='no-render' requires headless=True.")
            if getattr(sim_config.physics_cfg, "sync_to_renderer", None) is True:
                raise ValueError("sync_to_renderer=True requires a native renderer.")

        if type(sim_config.device) is str:
            self.device = torch.device(sim_config.device)
        else:
            self.device = sim_config.device

        if self.device.type == "cuda":
            if self.device.index is not None and sim_config.gpu_id != self.device.index:
                logger.log_warning(
                    f"Conflict gpu_id {sim_config.gpu_id} and device index {self.device.index}. Using device index."
                )
                sim_config.gpu_id = self.device.index

                self.device = torch.device(f"cuda:{sim_config.gpu_id}")

        world_config.gpu_id = sim_config.gpu_id

        # Apply backend-specific WorldConfig fields (default tolerances/GPU flags
        # or the Newton cfg) via the active backend.
        self.physics.configure_world(world_config, sim_config)

        return world_config

    def _init_sim_resources(self) -> None:
        """Initialize the default simulation resources."""
        from embodichain.data.assets import SimResources

        self._default_resources = SimResources()

    def _register_joint_dc_motor_control(
        self, uid: str, robot_parameters: dict[str, Any]
    ) -> Any:
        """Install one batched explicit motor before scene preparation."""
        if not self.is_newton_backend:
            raise RuntimeError("Graph joint motors require the Newton backend.")
        if uid not in self._robots and uid not in self._articulations:
            raise KeyError(f"Robot or articulation {uid!r} is not declared.")
        scene = self._spawn_scene
        if scene.builder.is_finalized:
            raise RuntimeError("Joint motors must be registered before prepare().")
        from embodichain.lab.sim._joint_motor import _BatchedJointDCMotorControl

        paths = tuple(f"{arena}/{uid}" for arena in scene.arena_names)
        control = _BatchedJointDCMotorControl(robot_parameters, paths)
        scene.builder.add_runtime_control(control)
        return control

    def register_kinematic_joint_trajectory(
        self,
        uid: str,
        joint_positions: torch.Tensor | np.ndarray,
        *,
        fps: float | None = None,
        root_poses: torch.Tensor | np.ndarray | None = None,
        joint_names: Sequence[str] | None = None,
        initialize_pose: bool = False,
    ) -> None:
        """Register a Newton kinematic joint trajectory for every arena.

        The leading trajectory dimension follows EmbodiChain's batched arena
        layout. Each arena row is lowered to one DexSim runtime control with
        the corresponding concrete Spawn articulation path. Row zero is the
        initial sample; when ``fps`` is omitted, each call to :meth:`update`
        advances to the next sample.

        .. attention::
            Declare the target robot or articulation first, then call this
            method before :meth:`prepare`. Runtime controls are part of the
            finalized Newton simulation pipeline and cannot be added later.

        Args:
            uid: UID of a robot or articulation declared on this manager.
            joint_positions: Batched positions in the articulation's public
                qpos order with shape ``(num_envs, frames, dof)``.
            fps: Optional trajectory sample rate. When omitted, samples advance
                once per EmbodiChain physics frame.
            root_poses: Optional batched world-space root transforms with shape
                ``(num_envs, frames, 4, 4)``.
            joint_names: Optional authored joint order for the command columns.
            initialize_pose: Seed the articulation and its model from the first sample.

        Raises:
            RuntimeError: If the active backend is not Newton, the Spawn scene
                is already finalized, or its arena count is inconsistent.
            KeyError: If ``uid`` is not a declared robot or articulation.
            ValueError: If an input has an invalid batch shape or non-finite
                values.
        """
        if not isinstance(uid, str) or not uid:
            raise ValueError("uid must be a non-empty string.")
        if not self.is_newton_backend:
            raise RuntimeError(
                "Kinematic joint trajectory controls require the Newton backend."
            )
        if uid not in self._robots and uid not in self._articulations:
            raise KeyError(f"Robot or articulation {uid!r} is not declared.")

        scene = self._spawn_scene
        if scene.builder.is_finalized:
            raise RuntimeError(
                "Kinematic joint trajectories must be registered before "
                "SimulationManager.prepare()."
            )

        if isinstance(joint_positions, torch.Tensor):
            positions = joint_positions.detach().cpu().numpy()
        else:
            positions = np.asarray(joint_positions)
        positions = np.asarray(positions, dtype=np.float32)
        expected_prefix = (self.num_envs,)
        if (
            positions.ndim != 3
            or positions.shape[:1] != expected_prefix
            or positions.shape[1] == 0
            or positions.shape[2] == 0
        ):
            raise ValueError(
                "joint_positions must have non-empty shape "
                f"({self.num_envs}, frames, dof); got {positions.shape}."
            )
        if not np.isfinite(positions).all():
            raise ValueError("joint_positions must contain only finite values.")

        poses: np.ndarray | None = None
        if root_poses is not None:
            if isinstance(root_poses, torch.Tensor):
                poses = root_poses.detach().cpu().numpy()
            else:
                poses = np.asarray(root_poses)
            poses = np.asarray(poses, dtype=np.float32)
            expected_shape = (self.num_envs, positions.shape[1], 4, 4)
            if poses.shape != expected_shape:
                raise ValueError(
                    f"root_poses must have shape {expected_shape}; got {poses.shape}."
                )
            if not np.isfinite(poses).all():
                raise ValueError("root_poses must contain only finite values.")

        arena_names = scene.arena_names
        if len(arena_names) != self.num_envs:
            raise RuntimeError(
                "Spawn arena count does not match SimulationManager.num_envs: "
                f"{len(arena_names)} != {self.num_envs}."
            )

        from dexsim.engine.newton_physics import KinematicJointTrajectoryControl

        controls = tuple(
            KinematicJointTrajectoryControl(
                f"{arena_name}/{uid}",
                positions[env_index],
                fps=fps,
                root_poses=None if poses is None else poses[env_index],
                **({"joint_names": joint_names} if joint_names is not None else {}),
                **({"initialize_pose": True} if initialize_pose else {}),
            )
            for env_index, arena_name in enumerate(arena_names)
        )
        for control in controls:
            scene.builder.add_runtime_control(control)

    def _newton_contact_batch(
        self,
        uid: str,
        link_name: str | None,
        link_names: Sequence[str] | None,
        env_ids: Sequence[int] | torch.Tensor | None,
    ) -> tuple[Any, tuple[str, ...] | None, list[int] | None]:
        """Reuse the topology-bound object views, including static colliders."""
        from ._startup_summary import scene_is_ready

        if not self.is_newton_backend or not scene_is_ready(self):
            raise RuntimeError(
                "Prepare the Newton scene before accessing contact properties."
            )
        if link_names is not None and (
            link_name is not None or isinstance(link_names, str)
        ):
            raise ValueError("Use link_name or a sequence of link_names.")
        links = (
            tuple(link_names)
            if link_names is not None
            else ((link_name,) if link_name is not None else None)
        )
        if uid in self._rigid_objects:
            if links is not None:
                raise ValueError("Rigid objects do not accept link names.")
            body = self._rigid_objects[uid]
            view = (
                body._static_friction_view()
                if body._data is None
                else body._data.body_view
            )
        elif uid in self._robots or uid in self._articulations:
            if not links:
                raise ValueError("Specify link_name or link_names for an articulation.")
            arm = self._robots[uid] if uid in self._robots else self._articulations[uid]
            view = arm._data.articulation_view
        else:
            raise KeyError(f"No rigid object, robot or articulation named {uid!r}.")
        batch = view.batch
        rows = (
            None if env_ids is None else self._normalize_env_ids(env_ids, self.num_envs)
        )
        if len(batch) != self.num_envs and rows != []:
            if len(batch) != 1 or (rows is not None and len(rows) != self.num_envs):
                raise ValueError("A shared contact target needs all environments.")
            rows = None
        return batch, links, rows

    def get_newton_solver_friction(
        self,
        uid: str,
        *,
        link_name: str | None = None,
        link_names: Sequence[str] | None = None,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Read the live MuJoCo geom friction of primary collision shapes.

        This diagnostic synchronizes the device. Call between steps outside CUDA
        Graph capture. Explicit contact pairs may override the geom coefficients.

        Args:
            uid: Rigid object, robot or articulation UID.
            link_name: A single articulation link.
            link_names: Ordered, unique links, mutually exclusive with link_name.
            env_ids: Ordered environment indices, or all replicas.

        Returns:
            Detached CPU float32 tensor of shape (N, L, 3) in sliding, torsional,
            rolling order. Rigid bodies have L = 1. A shared target has one row.
        """
        batch, links, rows = self._newton_contact_batch(
            uid, link_name, link_names, env_ids
        )
        if rows == []:
            return torch.empty(
                (0, len(links) if links else 1, 3), dtype=torch.float32, device="cpu"
            )
        if rows is not None:
            batch = batch.select(rows)
        if links is None:
            return torch.from_numpy(batch.get_solver_friction()).unsqueeze(1)
        return torch.from_numpy(batch.get_link_solver_friction(link_names=links))

    def get_newton_contact_properties(
        self,
        uid: str,
        *,
        fields: Sequence[str] | None = None,
        link_name: str | None = None,
        link_names: Sequence[str] | None = None,
        env_ids: Sequence[int] | torch.Tensor | None = None,
        out: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Read current primary-shape properties in requested environment and link order.

        Use the field names of :meth:`set_newton_contact_properties`. By default
        read dynamic friction, or all keys in ``out`` if provided. For N selected
        replicas and L links each tensor has shape (N, L). Rigid bodies use
        L = 1 and shared bodies have one row. ``solimp`` has shape (N, L, 5).
        Pass contiguous output tensors to reuse storage across calls.
        """
        batch, links, rows = self._newton_contact_batch(
            uid, link_name, link_names, env_ids
        )
        if fields is None:
            fields = tuple(out) if out is not None else ("dynamic_friction",)
        if isinstance(fields, str) or not fields or len(set(fields)) != len(fields):
            raise ValueError(
                "fields must be a non-empty sequence of distinct contact field names."
            )
        if set(fields) - _CONTACT_FIELDS.keys():
            raise ValueError(
                f"Unknown contact fields: {sorted(set(fields) - _CONTACT_FIELDS.keys())}"
            )
        shape = (len(batch) if rows is None else len(rows), len(links) if links else 1)
        if out is not None and set(out) != set(fields):
            raise ValueError("out must contain exactly the requested fields.")
        result = {}
        for field_name in fields:
            expected = shape + ((5,) if field_name == "solimp" else ())
            if out is None:
                value = torch.empty(expected, device=self.device, dtype=torch.float32)
            else:
                value = out[field_name]
                if not isinstance(value, torch.Tensor) or value.shape != expected:
                    raise ValueError(
                        f"{field_name} output must be a tensor of shape {expected}."
                    )
            result[field_name] = value
        outputs = {_CONTACT_FIELDS[k]: v for k, v in result.items()}
        if links is None:
            batch.fetch_contact_properties(rows=rows, **outputs)
        else:
            batch.fetch_link_contact_properties(link_names=links, rows=rows, **outputs)
        return result

    def set_newton_contact_properties(
        self,
        uid: str,
        *,
        link_name: str | None = None,
        link_names: Sequence[str] | None = None,
        env_ids: Sequence[int] | torch.Tensor | None = None,
        dynamic_friction: _ContactValue | None = None,
        torsional_friction: _ContactValue | None = None,
        rolling_friction: _ContactValue | None = None,
        ke: _ContactValue | None = None,
        kd: _ContactValue | None = None,
        kf: _ContactValue | None = None,
        ka: _ContactValue | None = None,
        kh: _ContactValue | None = None,
        restitution: _ContactValue | None = None,
        solimp: (
            Sequence[float]
            | Sequence[Sequence[float]]
            | Sequence[Sequence[Sequence[float]]]
            | np.ndarray
            | torch.Tensor
            | None
        ) = None,
        solmix: _ContactValue | None = None,
    ) -> int:
        """Edit all collision shapes of selected Newton bodies or links.

        Call between updates after :meth:`prepare`. Select one link with
        ``link_name`` or multiple links with ``link_names``. For N replicas and
        L links, pass a scalar, (N,), (N, 1), (1, L) or (N, L) values in
        selection order. Append a final axis of five for ``solimp``. Units
        match NewtonRigidBodyMaterialCfg. Unspecified fields stay unchanged.
        Solver support and scheduled writers are checked before the edit.
        Set rebuild-only fields such as condim when creating the scene.
        An explicit contact pair can override the edited shape properties.

        Returns:
            Number of object replicas edited. A failed preflight writes none.
        """
        batch, links, rows = self._newton_contact_batch(
            uid, link_name, link_names, env_ids
        )
        if rows == []:
            return 0
        values = dict(
            dynamic_friction=dynamic_friction,
            torsional_friction=torsional_friction,
            rolling_friction=rolling_friction,
            ke=ke,
            kd=kd,
            kf=kf,
            ka=ka,
            kh=kh,
            restitution=restitution,
            solimp=solimp,
            solmix=solmix,
        )
        edits = {_CONTACT_FIELDS[k]: v for k, v in values.items() if v is not None}
        if links is None:
            return batch.apply_contact_properties(rows=rows, **edits)
        return batch.apply_link_contact_properties(link_names=links, rows=rows, **edits)

    def register_contact_material_schedule(
        self,
        uid: str,
        keyframes: Mapping[str, Sequence[Sequence[float]]],
        *,
        link_names: Sequence[str] | None = None,
    ) -> None:
        """Register time-varying Newton contact properties for an asset.

        The manager expands the declared UID to the concrete Spawn path in
        every Arena. Supported keyframe tracks are ``dynamic_friction``,
        ``stiffness``, and ``damping``; each track contains ``(time, value)``
        pairs and is sampled piecewise-constantly in simulation time.

        .. attention::
            Declare the rigid object, robot, or articulation first and call
            this method before :meth:`prepare`. Runtime controls are part of
            the finalized Newton pipeline and cannot be added later.

        Args:
            uid: UID of a declared rigid object, robot, or articulation.
            keyframes: Contact-property tracks keyed by property name.
            link_names: Optional articulation-link names to update. ``None``
                updates every collision shape belonging to the target.

        Raises:
            RuntimeError: If the backend is not Newton, the scene is already
                finalized, or its Arena count is inconsistent.
            KeyError: If ``uid`` does not identify a declared supported asset.
            ValueError: If the UID or keyframes are invalid.
        """
        if not isinstance(uid, str) or not uid:
            raise ValueError("uid must be a non-empty string.")
        if not self.is_newton_backend:
            raise RuntimeError("Contact material schedules require the Newton backend.")
        if (
            uid not in self._rigid_objects
            and uid not in self._robots
            and uid not in self._articulations
        ):
            raise KeyError(
                f"Rigid object, robot, or articulation {uid!r} is not declared."
            )

        scene = self._spawn_scene
        if scene.builder.is_finalized:
            raise RuntimeError(
                "Contact material schedules must be registered before "
                "SimulationManager.prepare()."
            )
        arena_names = scene.arena_names
        if len(arena_names) != self.num_envs:
            raise RuntimeError(
                "Spawn arena count does not match SimulationManager.num_envs: "
                f"{len(arena_names)} != {self.num_envs}."
            )

        from dexsim.engine.newton_physics import ContactMaterialSchedule

        controls = tuple(
            ContactMaterialSchedule(
                f"{arena_name}/{uid}",
                keyframes,
                link_names=link_names,
            )
            for arena_name in arena_names
        )
        for control in controls:
            scene.builder.add_runtime_control(control)

    def register_particle_contact_material_schedule(
        self,
        keyframes: Mapping[str, Sequence[Sequence[float]]],
        *,
        uid: str | None = None,
    ) -> None:
        """Register time-varying Newton particle contact properties.

        Supported tracks are ``dynamic_friction``, ``stiffness``, and
        ``damping``. Values are sampled piecewise-constantly in simulation
        time. Supply ``uid`` for a DexUni cloth/soft-body material; otherwise
        register the legacy scene-wide control for other Newton solvers.

        .. attention::
            Register before :meth:`prepare`. Targeted DexUni controls support
            CUDA Graph replay. The legacy scene-wide host control requires
            direct Newton stepping and disables graph replay.

        Args:
            keyframes: Particle contact-property tracks containing ``(time,
                value)`` pairs.
            uid: Optional declared deformable UID for DexUni object materials.

        Raises:
            RuntimeError: If the backend is not Newton or the scene is already
                finalized.
            ValueError: If the keyframes are invalid.
            KeyError: If ``uid`` is not a declared deformable.
        """
        if not self.is_newton_backend:
            raise RuntimeError(
                "Particle contact material schedules require the Newton backend."
            )
        scene = self._spawn_scene
        if scene.builder.is_finalized:
            raise RuntimeError(
                "Particle contact material schedules must be registered before "
                "SimulationManager.prepare()."
            )

        if uid is not None:
            if uid not in self._deformable_objects:
                raise KeyError(f"Deformable object {uid!r} is not declared.")
            arena_names = scene.arena_names
            if len(arena_names) != self.num_envs:
                raise RuntimeError(
                    "Spawn arena count does not match SimulationManager.num_envs."
                )
            from dexsim.engine import newton_physics

            control_type = getattr(
                newton_physics, "DexUniParticleContactMaterialSchedule", None
            )
            if control_type is None:
                raise RuntimeError(
                    "Targeted particle materials require a supporting DexSim build."
                )
            controls = tuple(
                control_type(keyframes, target=f"{arena_name}/{uid}")
                for arena_name in arena_names
            )
            for control in controls:
                scene.builder.add_runtime_control(control)
            return

        from dexsim.engine.newton_physics import ParticleContactMaterialSchedule

        scene.builder.add_runtime_control(ParticleContactMaterialSchedule(keyframes))

    def register_kinematic_nodal_trajectory(
        self,
        uid: str,
        node_indices: torch.Tensor | np.ndarray | Sequence[int],
        position_offsets: torch.Tensor | np.ndarray,
        *,
        fps: float | None = None,
        rebuild_self_contact_bvh: bool = False,
    ) -> None:
        """Register a Newton trajectory for selected deformable nodes.

        Each selected node is fixed during Newton model construction and then
        moved relative to the world position captured when the runtime control
        initializes. The manager expands the batched offsets to one control per
        Arena without exposing the private Spawn scene.

        When ``fps`` is provided, samples are linearly interpolated at Newton
        substep times. Otherwise one sample is consumed per substep. The final
        sample is held after the trajectory ends.

        .. attention::
            Declare the deformable first and clear the Newton ``ACTIVE`` bit in
            its ``particle_flags`` for every selected node. Then register this
            control before :meth:`prepare`. This host-side control makes Newton
            use direct substep launches instead of CUDA Graph replay. Surface
            node indices can follow an array-backed mesh directly; volume node
            indices refer to the generated tetrahedral simulation particles,
            not source-mesh vertices.

        Args:
            uid: UID of a deformable declared on this manager.
            node_indices: Shared one-dimensional simulation-particle indices.
            position_offsets: Batched world-frame position offsets with shape
                ``(num_envs, samples, selected_nodes, 3)``.
            fps: Optional trajectory sample rate in samples per second.
            rebuild_self_contact_bvh: Whether to request a full solver BVH
                rebuild at the start of every physics frame when supported.

        Raises:
            RuntimeError: If the active backend is not Newton, the Spawn scene
                is already finalized, or its Arena count is inconsistent.
            KeyError: If ``uid`` is not a declared deformable.
            TypeError: If node indices, ``fps``, or the BVH option have invalid
                types.
            ValueError: If an input has an invalid shape or value, or selected
                nodes were not configured as inactive particles.
        """
        if not isinstance(uid, str) or not uid:
            raise ValueError("uid must be a non-empty string.")
        if not self.is_newton_backend:
            raise RuntimeError(
                "Kinematic nodal trajectory controls require the Newton backend."
            )
        if uid not in self._deformable_objects:
            raise KeyError(f"Deformable object {uid!r} is not declared.")

        scene = self._spawn_scene
        if scene.builder.is_finalized:
            raise RuntimeError(
                "Kinematic nodal trajectories must be registered before "
                "SimulationManager.prepare()."
            )

        if isinstance(node_indices, torch.Tensor):
            raw_indices = node_indices.detach().cpu().numpy()
        else:
            raw_indices = np.asarray(node_indices)
        if raw_indices.ndim != 1 or raw_indices.size == 0:
            raise ValueError("node_indices must be a non-empty one-dimensional array.")
        if raw_indices.dtype.kind not in "iu":
            raise TypeError("node_indices must contain integers.")
        if np.any(raw_indices < 0):
            raise ValueError("node_indices must be non-negative.")
        if np.any(raw_indices > np.iinfo(np.int32).max):
            raise ValueError("node_indices exceed the supported int32 range.")
        indices = np.asarray(raw_indices, dtype=np.int32)
        if len(np.unique(indices)) != len(indices):
            raise ValueError("node_indices must not contain duplicates.")

        configured_flags = self._deformable_objects[uid].cfg.particle_flags
        if configured_flags is None:
            raise ValueError(
                "Kinematic nodes require particle_flags with the Newton ACTIVE "
                "bit cleared before model construction."
            )
        flags = np.asarray(configured_flags)
        if flags.ndim == 0:
            selected_flags = np.full(len(indices), int(flags), dtype=np.int64)
        elif flags.ndim == 1:
            if int(indices.max()) >= len(flags):
                raise ValueError(
                    "node_indices exceed the configured particle_flags length: "
                    f"max index {int(indices.max())}, length {len(flags)}."
                )
            selected_flags = flags[indices]
        else:
            raise ValueError(
                "Configured particle_flags must be scalar or one-dimensional."
            )
        newton_active_particle_flag = 1
        if np.any(
            np.asarray(selected_flags, dtype=np.int64) & newton_active_particle_flag
        ):
            raise ValueError(
                "Every kinematic node must have the Newton ACTIVE particle flag cleared."
            )

        if isinstance(position_offsets, torch.Tensor):
            offsets = position_offsets.detach().cpu().numpy()
        else:
            offsets = np.asarray(position_offsets)
        offsets = np.asarray(offsets, dtype=np.float32)
        if (
            offsets.ndim != 4
            or offsets.shape[0] != self.num_envs
            or offsets.shape[1] == 0
            or offsets.shape[2:] != (len(indices), 3)
        ):
            raise ValueError(
                "position_offsets must have non-empty shape "
                f"({self.num_envs}, samples, {len(indices)}, 3); got "
                f"{offsets.shape}."
            )
        if not np.isfinite(offsets).all():
            raise ValueError("position_offsets must contain only finite values.")

        if fps is not None:
            if isinstance(fps, bool) or not isinstance(
                fps, (int, float, np.integer, np.floating)
            ):
                raise TypeError("fps must be a finite positive number or None.")
            fps = float(fps)
            if not np.isfinite(fps) or fps <= 0.0:
                raise ValueError("fps must be a finite positive number.")
        if not isinstance(rebuild_self_contact_bvh, bool):
            raise TypeError("rebuild_self_contact_bvh must be a bool.")

        arena_names = scene.arena_names
        if len(arena_names) != self.num_envs:
            raise RuntimeError(
                "Spawn arena count does not match SimulationManager.num_envs: "
                f"{len(arena_names)} != {self.num_envs}."
            )

        from embodichain.lab.sim._runtime_controls import (
            _KinematicNodalTrajectoryControl,
        )

        controls = tuple(
            _KinematicNodalTrajectoryControl(
                f"{arena_name}/{uid}",
                indices,
                offsets[env_index],
                fps=fps,
                rebuild_self_contact_bvh=rebuild_self_contact_bvh,
            )
            for env_index, arena_name in enumerate(arena_names)
        )
        for control in controls:
            scene.builder.add_runtime_control(control)

    def add_runtime_control(
        self,
        control: Any | Callable[[str, int], Any],
    ) -> tuple[Any, ...]:
        """Register DexSim Newton runtime controls before :meth:`prepare`.

        Use this for controls that have no dedicated ``register_*`` method,
        such as ``RealtimeJointTargetControl``, ``PinnedParticleControl`` or
        ``IndexedConveyorControl`` from ``dexsim.engine.newton_physics``.

        Pass either one control instance, which is registered once for the
        whole scene, or a factory called as ``factory(arena_name, env_index)``
        for every environment. Controls address entities by Spawn path, which
        is ``f"{arena_name}/{uid}"`` for an object declared with ``uid``.

        Args:
            control: A ``RuntimeControl`` instance, or a per-environment
                factory returning one.

        Returns:
            The registered controls, in environment order for a factory.
            Keep them to drive live controls such as joint targets.

        Raises:
            RuntimeError: If the backend is not Newton, the Spawn scene is
                already finalized, or its arena count is inconsistent.
            TypeError: If a control is not a ``RuntimeControl``.
        """
        from dexsim.engine.newton_physics import runtime_control as native_controls
        from dexsim.engine.newton_physics.runtime_control import RuntimeControl

        if not self.is_newton_backend:
            raise RuntimeError("Runtime controls require the Newton backend.")
        scene = self._spawn_scene
        if scene.builder.is_finalized:
            raise RuntimeError(
                "Runtime controls must be registered before "
                "SimulationManager.prepare()."
            )
        if isinstance(control, RuntimeControl):
            controls: tuple[Any, ...] = (control,)
        elif callable(control):
            arena_names = scene.arena_names
            if len(arena_names) != self.num_envs:
                raise RuntimeError(
                    "Spawn arena count does not match SimulationManager.num_envs: "
                    f"{len(arena_names)} != {self.num_envs}."
                )
            controls = tuple(
                control(arena_name, env_index)
                for env_index, arena_name in enumerate(arena_names)
            )
        else:
            raise TypeError(
                "control must be a RuntimeControl or a factory returning one."
            )
        for item in controls:
            if not isinstance(item, RuntimeControl):
                raise TypeError(
                    "Runtime control factories must return RuntimeControl "
                    f"instances; got {type(item).__name__}."
                )
        connection_types = tuple(
            cls
            for name in ("ParticleSeamReleaseControl", "ParticleCurveDriveControl")
            if (cls := getattr(native_controls, name, None)) is not None
        )
        for item in controls:
            scene.builder.add_runtime_control(item)
            if isinstance(item, connection_types):
                self._has_deformable_runtime_control = True
        return controls

    def prepare(self) -> None:
        """Materialize declarations, bind state, and restore camera parents."""
        self._require_open()
        self._ready_spawn_topology_revision = -1
        managed_sensors = getattr(self, "_managed_sensors", {})
        scene = self._spawn_scene
        result = scene.builder.result
        if (
            not scene.builder.is_finalized
            or result is None
            or result.needs_rebuild
            or scene.builder.has_pending_changes
        ):
            if result is not None:
                for sensor in managed_sensors.values():
                    sensor._unbind()
                # Clear configured parent paths before rebuilding native links;
                # semantic parent resolution is retried after facade binding.
                for sensor in self._sensors.values():
                    if (
                        isinstance(sensor, Camera)
                        and sensor.cfg.extrinsics.parent is not None
                    ):
                        sensor._detach_from_parent_nodes()
            self.physics._prepare_scene_build()
            result = scene.commit()
            self._env = result.get_arena("default")
            self._arenas = [result.get_arena(name) for name in scene.arena_names]
            self.__dict__.pop("arena_offsets", None)
            if (
                self._default_plane is None
                and self.sim_config.enable_ground_plane
                and "default_plane" in scene
            ):
                self._bind_default_plane(scene.handles("default_plane")[0])

        # Runtime readiness belongs to the SimulationManager. Keep this and
        # facade binding outside the topology-change branch so a failed call
        # remains retryable without rematerializing the scene.
        scene.prepare_runtime_config(result)
        self._prepare_spawn_runtime(result)
        scene.bind()
        for constraint in getattr(self, "_constraints", {}).values():
            constraint._bind(int(result.topology_revision))
        self._prepare_partitioned_particle_meshes()
        if getattr(scene, "has_visual_composition", False) is True:
            scene.bind_visuals()
        if (
            self.num_envs > 1
            and self._fluid_objects
            and not self.physics.supports_fluid_worlds
        ):
            raise NotImplementedError(
                "Batched DexUni fluids require world isolation and selected-world reset."
            )
        for visual in getattr(self, "_visual_objects", {}).values():
            if visual.is_spawn_bound:
                visual._sync_spawn_state()
        self._sync_spawn_render_state(result)

        topology_revision = int(result.topology_revision)
        if (
            getattr(self, "_camera_attachment_topology_revision", -1)
            != topology_revision
        ):
            self._attach_parented_cameras()
            self._camera_attachment_topology_revision = topology_revision
        for sensor in managed_sensors.values():
            if sensor._bound_topology != topology_revision:
                self._bind_sensor(sensor, topology_revision)
        self._ready_spawn_topology_revision = topology_revision
        self._refresh_marker_attachments()
        self._prepare_mounted_sensors()

    def _prepare_mounted_sensors(self) -> None:
        """Construct deferred USD cameras only after the caller finalizes the scene."""
        if getattr(self, "_materializing_mounted_sensors", False):
            return
        pending = getattr(self, "_pending_mounted_sensors", {})
        self._materializing_mounted_sensors = True
        try:
            for uid in tuple(pending):
                cfg = pending.pop(uid)
                try:
                    self.add_sensor(cfg)
                except Exception:
                    pending[uid] = cfg
                    raise
        finally:
            self._materializing_mounted_sensors = False

    def _prepare_partitioned_particle_meshes(self) -> None:
        cuts = getattr(self, "_material_point_cuts", {})
        if not cuts or not self.has_native_renderer:
            return
        skins = getattr(self, "_partitioned_particle_meshes", None)
        if skins is None:
            skins = self._partitioned_particle_meshes = {}
        first_id = sum(len(mesh.ids) for mesh in skins.values())
        for uid, controls in cuts.items():
            asset = self._deformable_objects[uid]
            options = asset.cfg.model.partitioned_mesh
            if options is None:
                continue
            from .objects.deformable._partitioned_mesh import _PartitionedMesh

            for index in range(len(controls)):
                if (uid, index) not in skins:
                    mesh = _PartitionedMesh(self, asset, index, options, first_id)
                    skins[uid, index] = mesh
                    first_id += len(mesh.ids)

    def _prepare_spawn_runtime(self, result: Scene) -> None:
        """Prepare backend runtime buffers for one Spawn topology revision."""
        topology_revision = int(result.topology_revision)
        if getattr(self, "_prepared_spawn_topology_revision", -1) == topology_revision:
            return
        self.physics.prepare_spawn_runtime(result)
        self._prepared_spawn_topology_revision = topology_revision

    def _sync_spawn_render_state(self, result: Scene) -> None:
        """Publish newly bound state once for each Spawn topology revision."""
        topology_revision = int(result.topology_revision)
        if (
            getattr(self, "_synced_spawn_render_topology_revision", -1)
            == topology_revision
        ):
            return
        self._invalidate_gaussian_captures()
        self.physics.sync_render_state(result)
        if getattr(self._spawn_scene, "has_visual_composition", False) is True:
            self._spawn_scene.sync_visuals()
        self._synced_spawn_render_topology_revision = topology_revision
        self._render_updates_flushed = False
        if getattr(self, "_render_state_published", None) is not None:
            self._render_state_published = True

    def _ensure_render_state(self, *, wait: bool = True) -> None:
        """Share state publication and, when needed, completion within a frame."""
        # Native fluid staging can discard updates when both copy slots are
        # occupied. Complete each publication before reusing those slots.
        wait = wait or bool(getattr(self, "_fluid_objects", {}))
        if getattr(self, "_render_state_published", None) is True:
            if wait and not getattr(self, "_render_updates_flushed", False):
                self._flush_native_render_updates()
            return
        if wait:
            self.sync_render_state()
        else:
            self._publish_render_state()
        if getattr(self, "_render_state_published", None) is not None:
            self._render_state_published = True

    @contextmanager
    def render_frame(
        self,
        *,
        force_visualization: bool = False,
        capture_camera_images: bool = True,
    ) -> Iterator[None]:
        """Share one state publication across the frame's visual consumers.

        Render camera observations inside this context. On exit, due recording
        and Viser frames consume the same state. An open native window is a
        consumer even when automatic Newton synchronization is disabled. Window
        publication does not wait for native render completion unless the scene
        contains fluids with bounded native staging. Camera reads and due
        captures wait when they consume that publication.

        .. attention::
            Complete physics steps, resets and direct state writes before
            entering. If state must change inside the context, explicitly call
            :meth:`sync_render_state` afterwards. Publication is never cached
            across contexts or independent camera/visualization calls.

        Args:
            force_visualization: Bypass the Viser frame-rate limiter.
            capture_camera_images: Allow Viser to capture camera images.

        Yields:
            Control to the caller rendering this frame's camera observations.
        """
        previous = getattr(self, "_render_state_published", None)
        self._render_state_published = False
        self._render_updates_flushed = False
        record_dt = self._pending_record_dt
        self._pending_record_dt = 0.0
        frame_complete = False
        try:
            if self.is_window_opened or (
                record_dt > 0 and self.physics._requires_step_render_sync
            ):
                self._ensure_render_state(wait=False)
            self._process_window_capture_requests()
            yield
            if (
                self._window_record_state is not None
                and self._window_record_state.capture_from_sim_update
                and record_dt > 0
            ):
                with self.profiler.section("window_record_capture"):
                    self._step_window_record_from_sim_update(
                        self._window_record_state, record_dt
                    )
            frame_complete = True
            if self.sim_config.visualization.backend in {"viser", "dexsim-web"}:
                with self.profiler.section("visualization_capture"):
                    self.capture_visualization_safely(
                        force=force_visualization,
                        capture_camera_images=capture_camera_images,
                    )
        finally:
            if not frame_complete:
                self._pending_record_dt += record_dt
            # A nested frame may contain an explicit publication after a state
            # edit. Never restore an outer frame's obsolete publication flag.
            self._render_state_published = None if previous is None else False
            self._render_updates_flushed = False

    def sync_render_state(self) -> None:
        """Publish current physics state to render resources without stepping.

        Use this after direct state writes, such as an environment reset, and
        before reading cameras or publishing a visualization frame. Native
        render uploads, including marker edits, complete before this returns.

        Raises:
            RuntimeError: If the Spawn scene has not been prepared or native
                render publication fails.
        """
        self._publish_render_state()
        self._flush_native_render_updates()
        if getattr(self, "_render_state_published", None) is not None:
            self._render_state_published = True

    def _publish_render_state(self) -> None:
        """Stage physics and marker state for asynchronous native rendering."""
        if getattr(self, "_render_state_published", None) is not None:
            self._render_state_published = False
        self._render_updates_flushed = False
        result = self.spawn_result
        if result is None:
            raise RuntimeError(
                "Render-state synchronization requires a prepared Spawn scene."
            )
        try:
            self.physics.sync_render_state(result)
            for mesh in getattr(self, "_partitioned_particle_meshes", {}).values():
                mesh.publish()
            if getattr(self._spawn_scene, "has_visual_composition", False) is True:
                self._spawn_scene.sync_visuals()
            self._refresh_marker_attachments()
        except Exception:
            # Native batch writes may have committed only a prefix. A retry
            # must publish every binding again before any capture is accepted.
            self._invalidate_gaussian_captures()
            raise

    def _flush_native_render_updates(self) -> None:
        """Complete native uploads before synchronous consumers read them."""
        try:
            if self.has_native_renderer:
                status = self._world._flush_render_updates()
                if status < 0:
                    raise RuntimeError(
                        f"Native render-state publication failed: {status}."
                    )
        except Exception:
            self._invalidate_gaussian_captures()
            raise
        self._render_updates_flushed = True

    def enable_physics(self, enable: bool) -> None:
        """Enable or disable physics simulation.

        Args:
            enable (bool): whether to enable physics simulation.
        """
        if type(enable) is not bool:
            raise TypeError("enable must be a bool")
        self._world.enable_physics(enable)
        self._physics_enabled = enable

    @property
    def physics_enabled(self) -> bool:
        """Whether physics is enabled through this manager's owned runtime API."""
        return getattr(self, "_physics_enabled", True)

    def render_camera_group(self, group_ids: list[int]) -> None:
        """Synchronize physics state and render camera groups.

        An empty group list skips camera rendering. An open native window still
        consumes current state. Use :meth:`render_frame` to share publication
        with recording and browser visualization.

        Args:
            group_ids (list[int]): The list of camera group ids to render.

        Note: This interface is only valid when Ray Tracing rendering backend is enabled.
        """

        group_ids = list(dict.fromkeys(group_ids))
        if group_ids:
            self._ensure_render_state()
        elif self.is_window_opened:
            self._ensure_render_state(wait=False)
        if group_ids:
            requested = set(group_ids)
            cameras = []
            for sensor in self._sensors.values():
                if not isinstance(sensor, Camera):
                    continue
                owned = set(sensor.group_ids)
                if not requested.intersection(owned):
                    continue
                if not owned.issubset(requested):
                    raise ValueError(
                        f"Camera {sensor.uid!r} requires all of its group IDs "
                        "for a complete render."
                    )
                cameras.append(sensor)
            for sensor in cameras:
                sensor._capture_metadata = None
                sensor._pending_capture_metadata = None
            if (
                getattr(getattr(self, "_spawn_scene", None), "has_gaussians", False)
                is True
            ):
                for group_id in group_ids:
                    self._invalidate_gaussian_captures(group_id)
                    self._world.render_camera_group([group_id])
                    group_camera = next(
                        (sensor for sensor in cameras if group_id in sensor.group_ids),
                        None,
                    )
                    if (
                        group_camera is None
                        or not hasattr(group_camera, "_gaussian_active_on_target")
                        or group_camera._gaussian_active_on_target()
                    ):
                        self._capture_gaussian_status(group_id, camera=group_camera)
                    for sensor in cameras:
                        if group_id in sensor.group_ids:
                            sensor._snapshot_render_metadata()
            else:
                self._world.render_camera_group(group_ids)
                for sensor in cameras:
                    sensor._snapshot_render_metadata()
            if getattr(self, "_sampling_sensors", {}).get("render"):
                self._sensor_frame_index = getattr(self, "_sensor_frame_index", 0) + 1
                self._sample_managed_sensors(
                    "render",
                    self._sensor_frame_index,
                    0.0,
                    rendered_camera_uids={camera.uid for camera in cameras},
                )
        if getattr(self, "_render_state_published", None) is None:
            self.poll_viewer()
        self._log_scene_summary()

    def _sample_managed_sensors(
        self,
        phase: str,
        boundary: int,
        dt: float,
        *,
        rendered_camera_uids: set[str] | None = None,
    ) -> None:
        previous_reads = getattr(self, "_hydroelastic_surface_reads", None)
        self._hydroelastic_surface_reads = {}
        try:
            for sensor in (
                getattr(self, "_sampling_sensors", {}).get(phase, {}).values()
            ):
                if (
                    rendered_camera_uids is not None
                    and isinstance(sensor, Camera)
                    and sensor.uid not in rendered_camera_uids
                ):
                    continue
                sensor._sample(
                    boundary, self.simulation_time, self.physics_step_index, dt
                )
        finally:
            self._hydroelastic_surface_reads = previous_reads

    def _plan_camera_groups(self, configs: Sequence[SensorCfg]) -> None:
        """Reserve startup camera slots before the first sensor is created."""
        if self.sim_config.render_cfg.gaussian.enabled:
            # Gaussian capture status is owned by one camera group and camera.
            return
        self._camera_group_pool.plan(configs)

    def _invalidate_gaussian_captures(
        self, group_ids: int | Sequence[int] | None = None
    ) -> None:
        """Discard capture identities before replacement or after failed writes."""
        captures = getattr(self, "_gaussian_captures", {})
        if group_ids is None:
            affected = None
            captures.clear()
        else:
            affected = (
                {group_ids} if isinstance(group_ids, Integral) else set(group_ids)
            )
            for group_id in affected:
                captures.pop(group_id, None)
        for sensor in getattr(self, "_sensors", {}).values():
            if not isinstance(sensor, Camera) or not getattr(
                sensor, "_capture_metadata", None
            ):
                continue
            if affected is None or not affected.isdisjoint(sensor.group_ids):
                sensor._capture_metadata = {"valid": False}

    def _capture_gaussian_status(
        self, group_id: int, *, camera: Camera | None = None
    ) -> dict[str, object]:
        """Capture completion immediately, before another group can overwrite it."""
        self._invalidate_gaussian_captures(group_id)
        status = dict(self._world.get_gaussian_frame_status())
        if (
            not status.get("valid")
            or not status.get("completed")
            or status.get("outcome") not in {"SUCCESS", "NO_VISIBLE_CONTENT"}
        ):
            raise RuntimeError(f"Gaussian capture failed: {status}")
        if status.get("group_id") != group_id:
            raise RuntimeError(
                f"Gaussian capture group mismatch: expected {group_id}, got {status}"
            )
        contract = dict(self._world.get_gaussian_output_contract())
        if (
            contract.get("group_id") != status["group_id"]
            or contract.get("frame_index") != status.get("frame_index")
            or not contract.get("completed")
            or not contract.get("same_frame_identity")
        ):
            raise RuntimeError(
                "Gaussian output contract changed between capture queries; render a fresh frame."
            )
        sensors = (
            [camera]
            if camera is not None
            else list(getattr(self, "_sensors", {}).values())
        )
        matched_camera = next(
            (
                sensor
                for sensor in sensors
                if isinstance(sensor, Camera) and group_id in sensor.group_ids
            ),
            None,
        )
        renderer_name = self._world.get_renderer_type().name
        approach_name: str | None = None
        shading_mode_name: str | None = None
        pipeline_state: dict[str, Any] | None = None
        if matched_camera is not None and hasattr(
            matched_camera, "get_render_pipeline_state"
        ):
            try:
                pipeline_state = matched_camera.get_render_pipeline_state()
            except Exception:
                pipeline_state = None
        if pipeline_state is not None:
            mode = pipeline_state.get("mode")
            if getattr(mode, "name", None):
                renderer_name = str(mode.name)
            approach = pipeline_state.get("gaussian_approach")
            if getattr(approach, "name", None):
                approach_name = str(approach.name)
        effective_getter = getattr(self._world, "get_gaussian_effective_config", None)
        if callable(effective_getter):
            try:
                normalized = effective_getter().get("normalized", {})
            except Exception:
                normalized = {}
            if approach_name is None:
                norm_approach = normalized.get("approach")
                if getattr(norm_approach, "name", None):
                    approach_name = str(norm_approach.name)
            norm_shading = normalized.get("shading_mode")
            if getattr(norm_shading, "name", None):
                shading_mode_name = str(norm_shading.name)
        gaussian_cfg = getattr(self.sim_config.render_cfg, "gaussian", None)
        if approach_name is None:
            configured_approach = getattr(gaussian_cfg, "approach", "splatting")
            approach_name = str(configured_approach).upper()
        if shading_mode_name is None:
            configured_shading = getattr(gaussian_cfg, "shading_mode", "captured_sh")
            shading_mode_name = str(configured_shading).upper()
        snapshot = {
            "status": status,
            "output_contract": contract,
            "frame_id": status.get("frame_index"),
            "simulation_time": self._visualization_sim_time,
            "renderer": renderer_name,
            "configured_offscreen_denoising": self.sim_config.render_cfg.denoising.offscreen,
            "gaussian_approach": approach_name,
            "gaussian_shading_mode": shading_mode_name,
            "gaussian_instances": self._spawn_scene._gaussian_capture_state(),
            "camera_pose_convention": "opengl",
            "length_unit": "meter",
            "tone_mapping_enabled": self.sim_config.render_cfg.tone_mapping_enabled,
            "exposure": self.sim_config.render_cfg.tone_mapping_exposure,
        }
        depth_contract = contract.get("depth")
        if (
            isinstance(depth_contract, Mapping)
            and "opacity_threshold" in depth_contract
        ):
            snapshot["depth_opacity_threshold"] = depth_contract["opacity_threshold"]
        if matched_camera is not None:
            snapshot["camera_id"] = matched_camera.uid
            snapshot["outputs"] = tuple(matched_camera.cfg.get_data_types())
            snapshot["intrinsics"] = matched_camera.get_intrinsics().detach().clone()
            snapshot["arena_poses"] = (
                matched_camera.get_arena_pose(to_matrix=True).detach().clone()
            )
            snapshot["env_ids"] = tuple(range(matched_camera.num_instances))
            if hasattr(matched_camera, "get_gaussian_sort_mode"):
                try:
                    snapshot["gaussian_sort_modes"] = (
                        matched_camera.get_gaussian_sort_mode()
                    )
                except Exception:
                    pass
        if not hasattr(self, "_gaussian_captures"):
            self._gaussian_captures = {}
        self._gaussian_captures[group_id] = snapshot
        return deepcopy(snapshot)

    def _find_managed_gaussian_owner(self, handle: Any) -> _GaussianTargetRecord:
        """Map a native Gaussian handle back to its owning VisualObject if managed."""
        for visual in getattr(self, "_visual_objects", {}).values():
            binding = getattr(visual, "_visual_binding", None)
            if binding is not None:
                for elem_idx, (element, handles) in enumerate(
                    zip(binding.elements, binding.handles)
                ):
                    if not element.gaussian:
                        continue
                    for env_idx, candidate in enumerate(handles):
                        if candidate is handle:
                            return _GaussianTargetRecord(
                                handle=handle,
                                visual=visual,
                                env_id=env_idx,
                                element_index=elem_idx,
                            )
            else:
                for env_idx, entity in enumerate(getattr(visual, "_entities", ())):
                    if entity is handle:
                        return _GaussianTargetRecord(
                            handle=handle,
                            visual=visual,
                            env_id=env_idx,
                            element_index=None,
                        )
        return _GaussianTargetRecord(handle=handle)

    def _resolve_gaussian_capture_records(
        self,
        targets: Sequence[VisualObject | str | Any],
        *,
        env_ids: Sequence[int] | None = None,
        element_id: str | None = None,
    ) -> tuple[_GaussianTargetRecord, ...]:
        """Resolve EmbodiChain visual facades or native handles with owner metadata."""
        scene = self._spawn_scene.builder.result
        if scene is None:
            raise RuntimeError(
                "Gaussian differentiable capture requires SimulationManager.prepare()."
            )
        from dexsim.scene import SpawnedGaussianSplat
        from dexsim.scene.objects import SpawnedRigidBody

        resolved: list[_GaussianTargetRecord] = []
        for target in targets:
            asset: Any = target
            if isinstance(target, str):
                if target in self._visual_objects:
                    asset = self._visual_objects[target]
                elif (
                    target in self._rigid_objects
                    or target in self._articulations
                    or target in self._robots
                ):
                    raise ValueError(
                        f"Gaussian differentiable capture target {target!r} must be a "
                        "physics-free VisualObject, not a physical RigidObject or Articulation."
                    )
                elif target in scene.handles:
                    resolved.append(
                        self._find_managed_gaussian_owner(scene.handles[target])
                    )
                    continue
                else:
                    raise ValueError(f"Unknown Gaussian capture target {target!r}.")
            if isinstance(asset, (RigidObject, Articulation)):
                raise ValueError(
                    f"Gaussian differentiable capture target {asset.uid!r} must be a "
                    "physics-free VisualObject, not a physical RigidObject or Articulation."
                )
            if isinstance(asset, (SpawnedGaussianSplat, SpawnedRigidBody)):
                resolved.append(self._find_managed_gaussian_owner(asset))
                continue
            if isinstance(asset, VisualObject):
                asset._require_bound()
                rows = asset._indices(env_ids)
                binding = getattr(asset, "_visual_binding", None)
                if binding is not None:
                    matched_groups = [
                        (elem_idx, handles)
                        for elem_idx, (element, handles) in enumerate(
                            zip(binding.elements, binding.handles)
                        )
                        if element.gaussian
                        and (element_id is None or element.config.id == element_id)
                    ]
                    if not matched_groups:
                        raise ValueError(
                            f"VisualObject {asset.uid!r} has no matching Gaussian visual element"
                            + (f" {element_id!r}." if element_id is not None else ".")
                        )
                    for elem_idx, handles in matched_groups:
                        for row in rows:
                            resolved.append(
                                _GaussianTargetRecord(
                                    handle=handles[row],
                                    visual=asset,
                                    env_id=row,
                                    element_index=elem_idx,
                                )
                            )
                else:
                    if element_id is not None:
                        raise ValueError(
                            f"USD-native Gaussian VisualObject {asset.uid!r} does not use explicit element_id selection."
                        )
                    for row in rows:
                        entity = asset._entities[row]
                        if not getattr(entity, "_gaussian_visuals", ()):
                            raise ValueError(
                                f"VisualObject {asset.uid!r} contains no Gaussian visuals."
                            )
                        resolved.append(
                            _GaussianTargetRecord(
                                handle=entity,
                                visual=asset,
                                env_id=row,
                                element_index=None,
                            )
                        )
                continue
            raise TypeError(
                f"Unsupported Gaussian capture target type: {type(target).__name__}."
            )
        return tuple(resolved)

    def _resolve_gaussian_capture_targets(
        self,
        targets: Sequence[VisualObject | str | Any],
        *,
        env_ids: Sequence[int] | None = None,
        element_id: str | None = None,
    ) -> tuple[Any, ...]:
        """Resolve EmbodiChain visual facades or native handles for differentiable capture."""
        return tuple(
            rec.handle
            for rec in self._resolve_gaussian_capture_records(
                targets, env_ids=env_ids, element_id=element_id
            )
        )

    def create_gaussian_renderer(
        self,
        targets: Sequence[GaussianTarget] = (),
        *,
        state_mode: str = "live",
    ) -> GaussianRenderer:
        """Bind a read-only GS-World renderer to prepared Gaussian visual roots.

        Args:
            targets: Ordered logical visual UIDs and environment IDs.
            state_mode: ``live`` for published state or ``snapshot`` to freeze it.

        Returns:
            A renderer preserving source frames and requested camera row order.
        """
        from embodichain.lab.gs_world.gaussian import GaussianRenderer

        return GaussianRenderer.from_simulation(self, targets, state_mode=state_mode)

    def bind_gaussian_capture(
        self,
        targets: Sequence[VisualObject | str | Any] = (),
        *,
        env_ids: Sequence[int] | None = None,
        element_id: str | None = None,
    ) -> GaussianCaptureBinding:
        """Bind Gaussian visuals (or cameras only) for differentiable CUDA capture.

        Returns a managed :class:`~embodichain.lab.sim.diff.GaussianCaptureBinding`
        so callers can pass EmbodiChain :class:`VisualObject` facades (or UIDs),
        :class:`~embodichain.lab.sim.diff.GaussianCameras` / :class:`Camera`
        sensors, and :class:`~embodichain.lab.sim.diff.GaussianAttributeOverride`
        entries without importing DexSim internals. Synchronizes staged visual
        transforms before creating the binding.

        .. attention::
            Differentiable capture requires a supporting DexSim build with CUDA PyTorch and
            ``GaussianRenderCfg(enabled=True, approach="splatting")``. Pass
            ``targets=()`` for camera-only optimization.

        Args:
            targets: Ordered physics-free :class:`VisualObject` facades, their
                UIDs, or native DexSim Gaussian handles/paths. Empty sequence
                selects camera-only differentiable rendering.
            env_ids: Optional environment indices to bind for each
                :class:`VisualObject` target (defaults to all environments).
            element_id: Optional visual element ID when a :class:`VisualObject`
                owns multiple Gaussian elements.

        Returns:
            Managed :class:`~embodichain.lab.sim.diff.GaussianCaptureBinding`
            supporting ``capture(...)``, ``snapshot()``, ``layout``,
            ``capabilities``, and ``initial_object_to_world(...)``.

        Raises:
            RuntimeError: If the scene is unprepared or Gaussian rendering is disabled.
            NotImplementedError: If the installed DexSim SDK lacks differentiable
                capture or the active approach is not ``"splatting"``.
            ValueError: If any target is invalid or owns physics.
        """
        scene = self._spawn_scene.builder.result
        if scene is None:
            raise RuntimeError(
                "bind_gaussian_capture() requires SimulationManager.prepare()."
            )
        binder = getattr(scene, "bind_gaussian_capture", None)
        if not callable(binder):
            raise NotImplementedError(
                "Differentiable Gaussian capture requires DexSim 0.7.0+."
            )
        if not self.sim_config.render_cfg.gaussian.enabled:
            raise RuntimeError(
                "bind_gaussian_capture() requires render_cfg.gaussian.enabled=True."
            )
        if self.sim_config.render_cfg.gaussian.uses_ray_tracing:
            raise NotImplementedError(
                "Differentiable Gaussian capture currently requires approach='splatting'."
            )
        self.sync_render_state()
        records = self._resolve_gaussian_capture_records(
            targets, env_ids=env_ids, element_id=element_id
        )
        native_binding = binder(tuple(rec.handle for rec in records))
        return GaussianCaptureBinding(self, native_binding, records)

    def bind_gaussian_poses(
        self,
        targets: Sequence[VisualObject | str | Any],
        *,
        env_ids: Sequence[int] | None = None,
        element_id: str | None = None,
    ) -> GaussianPoseBinding:
        """Bind Gaussian-only visual roots for differentiable pose fitting.

        Wraps DexSim's ``Scene.bind_gaussian_poses()``. Use the returned
        binding's ``capture(...)`` during optimization and
        ``apply_object_poses(...)`` to publish fitted detached transforms.
        For managed :class:`VisualObject` targets, ``apply_object_poses(...)``
        also updates the owning :class:`VisualObject` pose (or the bound
        element's per-environment transform on multi-element objects) and
        synchronizes render state so subsequent renders preserve the fitted
        poses.

        Args:
            targets: Nonempty sequence of physics-free :class:`VisualObject`
                facades, their UIDs, or native DexSim Gaussian handles/paths.
            env_ids: Optional environment indices to bind for each
                :class:`VisualObject` target (defaults to all environments).
            element_id: Optional visual element ID when a :class:`VisualObject`
                owns multiple Gaussian elements.

        Returns:
            Managed :class:`~embodichain.lab.sim.diff.GaussianPoseBinding`
            instance.

        Raises:
            RuntimeError: If the scene is unprepared or Gaussian rendering is disabled.
            NotImplementedError: If the installed DexSim SDK lacks differentiable
                pose binding or the active approach is not ``"splatting"``.
            ValueError: If ``targets`` is empty, invalid, or owns physics.
        """
        scene = self._spawn_scene.builder.result
        if scene is None:
            raise RuntimeError(
                "bind_gaussian_poses() requires SimulationManager.prepare()."
            )
        binder = getattr(scene, "bind_gaussian_poses", None)
        if not callable(binder):
            raise NotImplementedError(
                "Differentiable Gaussian pose binding requires DexSim 0.7.0+."
            )
        if not self.sim_config.render_cfg.gaussian.enabled:
            raise RuntimeError(
                "bind_gaussian_poses() requires render_cfg.gaussian.enabled=True."
            )
        if self.sim_config.render_cfg.gaussian.uses_ray_tracing:
            raise NotImplementedError(
                "Differentiable Gaussian pose binding currently requires approach='splatting'."
            )
        self.sync_render_state()
        records = self._resolve_gaussian_capture_records(
            targets, env_ids=env_ids, element_id=element_id
        )
        if not records:
            raise ValueError("bind_gaussian_poses() requires at least one target.")
        native_binding = binder(tuple(rec.handle for rec in records))
        return GaussianPoseBinding(self, native_binding, records)

    def update(
        self,
        physics_dt: float | None = None,
        step: int = 10,
        *,
        after_substep: Callable[[float], None] | None = None,
        render_final_step: bool = True,
    ) -> None:
        """Advance physics explicitly and publish the resulting simulation state.

        Each substep applies pending Gizmo controls before advancing the world,
        then updates simulation time, recording, and browser visualization.
        Physics does not advance in the background while the caller is idle.

        Args:
            physics_dt (float | None, optional): the time step for physics simulation. Defaults to None.
            step (int, optional): Number of manager physics intervals to advance.
                Each interval may contain multiple native integration steps,
                according to the backend configuration. Defaults to 10.
            after_substep: Observer called with the elapsed physics time after
                each manager physics interval, before recording and visualization. It runs
                inside this update call and is not retained by the manager.
            render_final_step: Render the final substep immediately. Gym defers
                it until after interval events, then enters :meth:`render_frame`
                around observations to share publication with other consumers.
        """
        with self.profiler.section("sim_update", is_root=True):
            with self.profiler.section("gpu_physics_check"):
                self.prepare()

            with self.profiler.section("physics_steps"):
                if physics_dt is None:
                    with self.profiler.section("resolve_physics_dt"):
                        physics_dt = self.sim_config.physics_dt
                for i in range(step):
                    with self.profiler.section("gizmo_update"):
                        self.update_gizmos()
                    with self.profiler.section("world_update"):
                        with _temporary_warp_kernel_log_suppression(
                            self.sim_config.physics_cfg
                        ):
                            self.physics._step(physics_dt)
                    self._visualization_sim_step += 1
                    self._visualization_sim_time += physics_dt
                    self._pending_record_dt += physics_dt
                    if getattr(self, "_sampling_sensors", {}).get("physics"):
                        self._sample_managed_sensors(
                            "physics", self.physics_step_index, physics_dt
                        )
                    if after_substep is not None:
                        with self.profiler.section("after_substep"):
                            after_substep(physics_dt)
                    self._refresh_marker_attachments()
                    if render_final_step or i < step - 1:
                        with self.render_frame(capture_camera_images=i == step - 1):
                            pass

            if step > 0:
                self._log_scene_summary()

    @property
    def simulation_time(self) -> float:
        """Return elapsed time advanced through this manager's ``update`` calls.

        The sum starts at manager construction and includes explicit warmup
        updates. It is published after each successful physics substep, before
        ``after_substep`` observers. Preparation and zero-duration render-state
        synchronization do not advance it; object/environment resets do not
        rewind it. Direct low-level backend/world calls are outside this clock.

        This manager-relative timeline can have an offset from a Task Program's
        episode-relative EnvironmentStepClock; consumers must map the domains
        explicitly instead of comparing their timestamps directly.
        """
        return self._visualization_sim_time

    def get_env(self, arena_index: int = -1) -> dexsim.environment.Arena:
        """Get the arena or env by index.

        If arena_index is -1, return the global env.
        If arena_index is valid, return the corresponding arena.

        Args:
            arena_index (int, optional): the index of arena to get, -1 for global env. Defaults to -1.

        Returns:
            dexsim.environment.Arena: The arena or global env.
        """
        if arena_index >= 0:
            if arena_index > len(self._arenas) - 1:
                logger.log_error(
                    f"Invalid arena index: {arena_index}. Current number of arenas: {len(self._arenas)}"
                )
            return self._arenas[arena_index]
        else:
            return self._env

    def visualize_point_cloud(
        self,
        points: torch.Tensor | np.ndarray,
        colors: torch.Tensor | np.ndarray | None = None,
        point_size: float = 2.0,
        name: str = "point_cloud",
    ) -> dexsim.models.PointCloud:
        """Visualize a static point cloud in the native simulation viewer.

        Each invocation creates a separate native point-cloud object. This
        convenience API is intended for static data, not incremental or
        streaming updates.

        Args:
            points: Point positions with shape ``(N, 3)``.
            colors: Optional per-point RGB or RGBA colors with shape ``(N, 3)``
                or ``(N, 4)``. Values in ``[0, 255]`` are normalized to
                ``[0, 1]``. The alpha channel of RGBA input is ignored by the
                native renderer. Defaults to green.
            point_size: Native renderer point size. Defaults to ``2.0``.
            name: Name assigned to the native point-cloud object.

        Returns:
            The native DexSim point-cloud handle.

        Raises:
            RuntimeError: If there is no active simulation environment.
            ValueError: If the points or colors do not have a supported shape.
        """
        if isinstance(points, torch.Tensor):
            points = points.detach().cpu().numpy()
        points = np.asarray(points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"Points must have shape (N, 3), got {points.shape}")
        if len(points) == 0:
            raise ValueError("Points array is empty")

        if colors is None:
            colors = np.tile(
                np.array((0.0, 1.0, 0.0), dtype=np.float32), (len(points), 1)
            )
        else:
            if isinstance(colors, torch.Tensor):
                colors = colors.detach().cpu().numpy()
            colors = np.asarray(colors)
            if colors.ndim != 2 or colors.shape[0] != len(points):
                raise ValueError(
                    f"Colors must have shape ({len(points)}, 3) or ({len(points)}, 4), "
                    f"got {colors.shape}"
                )
            if colors.shape[1] not in (3, 4):
                raise ValueError(
                    "Colors must have 3 (RGB) or 4 (RGBA) channels, "
                    f"got {colors.shape[1]}"
                )
            if colors.max() > 1.0:
                colors = colors / 255.0
            colors = np.asarray(colors[:, :3], dtype=np.float32)

        env = self.get_env()
        if env is None:
            raise RuntimeError("Simulation manager has no active simulation")

        point_cloud = env.create_point_cloud(name=name)
        point_cloud.add_points(points)
        point_cloud.set_colors(colors)
        point_cloud.set_point_size(point_size)

        logger.log_info(
            f"Created point cloud '{name}' with {len(points)} points "
            f"(point_size={point_size})"
        )
        return point_cloud

    def get_world(self) -> dexsim.World:
        return self._world

    def get_physics_scene(self) -> "PhysicsScene":
        """Return the Default backend's compatibility scene after Spawn preparation.

        Newton has no ``PhysicsScene`` facade and raises with guidance to use
        :attr:`spawn_result` instead.
        """
        return self.physics.get_scene()

    @property
    def viewer(self) -> Windows | _WebViewer | None:
        """Return the active local or Web viewport (camera and input operations)."""
        return getattr(self, "_web_viewer", None) or self._window

    @property
    def is_viewer_open(self) -> bool:
        """Whether a local window or Web application is available."""
        if getattr(self, "_web_viewer", None) is not None:
            return not self._web_viewer.closed
        return self._window is not None and self._world.is_window_initialized()

    def open_viewer(self) -> bool:
        """Open the selected presentation without changing physics or sensors.

        Returns:
            Whether the selected viewport is available. Viser has its own
            scene UI and does not expose a native viewport.
        """
        if self.sim_config.web:
            self.start_visualization()
            return self.is_viewer_open
        return self.open_window()

    def _setup_viewer_controls(self) -> None:
        """Bind native viewport controls through the shared registration owner."""
        self._enable_default_entity_gizmo()
        self._register_default_window_controls()

    def close_viewer(self) -> None:
        """Close the selected viewport on the World creator thread."""
        if self.sim_config.web:
            if self.is_window_recording():
                self.stop_window_record()
            self.stop_visualization()
        else:
            self.close_window()

    def poll_viewer(self) -> None:
        """Process controls and redraw while paused, without stepping physics.

        Call on the World creator thread from waiting or render-only loops.
        The native window runs its own event loop; Web renders are rate limited.
        """
        if getattr(self, "_web_viewer", None) is not None:
            self.capture_visualization_safely()

    def sleep(self, seconds: float) -> None:
        """Wait in wall time while keeping the Web viewport responsive.

        Args:
            seconds: Finite, nonnegative duration. Physics does not advance.

        Raises:
            ValueError: If the duration is negative or nonfinite.
        """
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("seconds must be finite and nonnegative.")
        if not self.sim_config.web:
            time.sleep(seconds)
            return
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.poll_viewer()
            time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))

    def wait_for_input(self, prompt: str = "") -> str:
        """Read a terminal line while keeping Web presentation responsive.

        Args:
            prompt: Text printed before waiting.

        Returns:
            The entered line without its trailing newline.

        Raises:
            EOFError: If the terminal input is closed.
        """
        if not self.sim_config.web:
            return input(prompt)
        import select
        import sys

        print(prompt, end="", flush=True)
        stream = sys.stdin
        descriptor = stream.fileno()
        line = bytearray()
        while True:
            self.poll_viewer()
            ready, _, _ = select.select([descriptor], [], [], 0.05)
            if not ready:
                continue
            # Do not combine fd readiness with buffered TextIO reads: readline
            # can consume future lines or block on a partial pipe write. Reading
            # one byte leaves subsequent prompts/terminal consumers untouched.
            value = os.read(descriptor, 1)
            if not value or value == b"\n":
                if not value and not line:
                    raise EOFError
                return line.decode(
                    stream.encoding or "utf-8", stream.errors or "strict"
                ).removesuffix("\r")
            line.extend(value)

    def can_open_native_window(self) -> bool:
        """Return whether the native DexSim window may be opened.

        Browser backends own presentation while configured or running, so a
        native window must not be opened for the same simulation.

        Returns:
            ``True`` unless a browser backend is configured or running.
        """
        return (
            self.sim_config.visualization.backend == "none"
            and self._visualization_runtime is None
        )

    def open_window(self) -> bool:
        """Open the native DexSim simulation window when allowed.

        Browser backends own presentation while configured or running. In that
        case this method safely skips the native window so launchers do not
        need a separate browser-backend condition.

        Returns:
            ``True`` when the native window is open, otherwise ``False``.
        """
        if not self.can_open_native_window():
            logger.log_info(
                "Skipping the native DexSim window because a browser backend "
                "is configured or running."
            )
            return False
        if self.is_window_opened:
            self._register_default_window_controls()
            return True
        self._world.open_window()
        self._window = self._world.get_windows()
        if self._window is None:
            return False
        self._enable_default_entity_gizmo()
        self._register_default_window_controls()
        self.is_window_opened = True
        if self.spawn_result is not None:
            self.sync_render_state()
        self._log_scene_summary()
        return True

    def close_window(self) -> None:
        """Close the simulation window."""
        if self.is_window_recording():
            self.stop_window_record()
        for _, gizmo in self.get_gizmo_items():
            gizmo.detach_native_window()
        capture_camera = getattr(self, "_window_capture_camera", None)
        if capture_camera is not None and hasattr(capture_camera, "is_open"):
            if capture_camera.is_open() and hasattr(capture_camera, "close_camera"):
                capture_camera.close_camera()
        self._world.close_window()
        self._window = None
        self._window_record_input_control = None
        self._window_capture_input_control = None
        self._window_capture_requests = queue.SimpleQueue()
        self._window_camera_pose_input_control = None
        self.is_window_opened = False

    def set_indirect_lighting(self, name: str) -> None:
        """Set indirect lighting.

        Args:
            name (str): name of path of the indirect lighting.
        """
        if name.startswith("/") is False:
            ibl_path = self._default_resources.get_ibl_path(name)
            logger.log_info(f"Set IBL {name} from sim default resources.")
        else:
            ibl_path = name
            logger.log_info(f"Set IBL {name} from custom path.")

        self._env.set_IBL(ibl_path)

    def set_emission_light(
        self, color: Sequence[float] | None = None, intensity: float | None = None
    ) -> None:
        """Set environment emission light.

        Args:
            color (Sequence[float] | None): color of the light.
            intensity (float | None): intensity of the light.
        """
        if color is not None:
            self._env.set_env_light_emission(color)
        if intensity is not None:
            self._env.set_env_light_intensity(intensity)

    # Reserved for the manager-owned shared ground Mesh. Arena IDs are unrelated.
    _GROUND_RENDER_CATEGORY = 1

    def _require_ground_plane_filtering(self) -> None:
        from dexsim.spawn import ObjectDesc

        if not (
            hasattr(ObjectDesc, "render_categories")
            and callable(
                getattr(dexsim.render.Camera, "set_excluded_render_categories", None)
            )
        ):
            raise RuntimeError(
                "Per-camera ground visibility requires a DexSim build with "
                "ObjectDesc.render_categories and Camera.set_excluded_render_categories"
            )

    def _declare_spawn_default_plane(self) -> None:
        """Declare the global ground in the World's Spawn scene."""

        if not self.sim_config.enable_ground_plane:
            return

        from dexsim.spawn import (
            CollisionApproximation,
            CollisionDesc,
            DexsimCollisionDesc,
            GeometryDesc,
            NewtonCollisionDesc,
            ObjectDesc,
            RenderDesc,
            RigidBodyPhysicsDesc,
        )

        default_length = 1000.0
        geometry = GeometryDesc.plane(default_length)
        repeat_uv_size = default_length / 2.0
        render = RenderDesc.from_geometry(
            geometry,
            material=self._spawn_default_plane_material,
        )
        render.uv_coords = np.asarray(
            [
                [0.0, 0.0],
                [repeat_uv_size, 0.0],
                [repeat_uv_size, repeat_uv_size],
                [0.0, repeat_uv_size],
            ],
            dtype=np.float32,
        )
        collision = CollisionDesc.from_geometry(
            geometry,
            approximation=CollisionApproximation.NONE,
        )
        collision.dexsim = DexsimCollisionDesc(
            dynamic_friction=0.5,
            static_friction=0.5,
        )
        collision.newton = NewtonCollisionDesc(mu=0.5)
        if self.sim_config.ground_plane_attrs is not None:
            physics = _resolve_rigid_physics(
                self.sim_config.ground_plane_attrs,
                newton_solver_type=self._active_newton_solver_type,
            )
            collision.dexsim = _compile_default_collision(physics)
            collision.newton = _compile_newton_collision(
                physics,
                newton_solver_type=self._active_newton_solver_type,
                author_shape_defaults=True,
            )
            collision.enable_collision = physics.collision_enabled
        collision.render_source_index = 0
        descriptor = ObjectDesc(
            name="default_plane",
            renders=[render],
            collisions=[collision],
            physics=RigidBodyPhysicsDesc.static(),
            per_env=False,
        )
        self._spawn_default_plane_descriptor = descriptor
        self._ground_plane_removed = False

        if hasattr(descriptor, "render_categories"):
            descriptor.render_categories = self._GROUND_RENDER_CATEGORY

        self._spawn_scene.declare(
            "rigid_object",
            "default_plane",
            descriptor,
        )
        handles = self._spawn_scene.handles("default_plane")
        if handles:
            self._bind_default_plane(handles[0])

    def _bind_default_plane(self, plane: Any) -> None:
        """Retain the spawned ground plane and apply its visibility."""
        self._default_plane = plane
        if self.has_native_renderer:
            plane.set_visible(self._spawn_default_plane_visibility)

    def configure_ground_plane_collision(
        self,
        *,
        enabled: bool = True,
        newton: NewtonCollisionDesc | None = None,
        geometry: GeometryDesc | None = None,
        omit_unused_visual: bool = False,
    ) -> None:
        """Configure ground collision before preparing scene physics.

        Args:
            enabled: Whether the default plane participates in collision.
            newton: Optional DexSim NewtonCollisionDesc for the plane.
            geometry: Optional DexSim GeometryDesc replacing the global ground
                geometry for both collision and rendering.
            omit_unused_visual: Omit the ground render mesh when the World uses
                NoRender and the caller declared no native render consumers.
                The collision geometry remains available to physics queries.

        Raises:
            RuntimeError: The scene physics has already been prepared.
            ValueError: The ground is disabled but enabling or editing it was requested.
        """
        if self.spawn_result is not None:
            raise RuntimeError("Ground collision must be configured before prepare().")
        if not self.sim_config.enable_ground_plane:
            if not enabled and newton is None and geometry is None:
                return
            raise ValueError(
                "The default ground plane is disabled; enable_ground_plane must "
                "be set before constructing the simulation."
            )
        if geometry is not None:
            from dataclasses import fields
            from dexsim.spawn import GeometryDesc

            for field in fields(GeometryDesc):
                value = getattr(geometry, field.name)
                setattr(
                    self._spawn_default_plane_descriptor.collisions[0],
                    field.name,
                    value,
                )
                setattr(
                    self._spawn_default_plane_descriptor.renders[0], field.name, value
                )
        collision = self._spawn_default_plane_descriptor.collisions[0]
        collision.enable_collision = enabled
        if newton is not None:
            collision.newton = newton
        # Default materializes the ground during declaration. Redeclaring also
        # updates its native collision and render geometry before prepare().
        self._spawn_scene.remove("default_plane")
        descriptor = self._spawn_default_plane_descriptor
        if (
            omit_unused_visual
            and not self.has_native_renderer
            and self._requires_native_renderer is False
        ):
            descriptor = replace(
                descriptor,
                renders=[],
                collisions=[replace(collision, render_source_index=None)],
            )
        self._spawn_scene.declare("rigid_object", "default_plane", descriptor)
        handles = self._spawn_scene.handles("default_plane")
        if handles:
            self._bind_default_plane(handles[0])

    def remove_ground_plane(self) -> None:
        """Remove the default global ground plane before preparing scene physics.

        Use this when an imported scene stage already authors its own per-arena
        ground geometry and solver ownership domain.

        Raises:
            RuntimeError: The scene physics has already been prepared.
        """
        if self.spawn_result is not None:
            raise RuntimeError(
                "The default ground plane must be removed before prepare()."
            )
        if self._spawn_scene is not None and "default_plane" in self._spawn_scene:
            self._spawn_scene.remove("default_plane")
        self._spawn_default_plane_descriptor = None
        self._default_plane = None
        self._ground_plane_removed = True

    def set_default_global_lighting(self) -> None:
        """Set default global lighting for the scene.

        Initialize environment emission without creating direct lights or
        changing existing scene lights. Add direct lights explicitly through
        :meth:`add_light` or the task's lighting configuration.
        """
        self._require_native_renderer("Default global lighting")
        self.set_emission_light([0.92, 0.95, 1.0], 80.0)

    def set_default_background(self) -> None:
        """Set default background."""
        self._require_native_renderer("Default background")
        mat_name = "plane_mat"
        mat_path = self._default_resources.get_material_path("PlaneDark")
        color_texture = os.path.join(mat_path, "PlaneDark_2K_Color.jpg")
        roughness_texture = os.path.join(mat_path, "PlaneDark_2K_Roughness.jpg")
        mat = self.create_visual_material(
            cfg=VisualMaterialCfg(
                uid=mat_name,
                base_color_texture=color_texture,
                roughness_texture=roughness_texture,
                roughness=1.0,
            )
        )

        material = mat.get_instance("plane_mat").mat
        # Consumed by _declare_spawn_default_plane(). Keeping the native
        # material in the descriptor preserves the VisualMaterial registry
        # used by visual randomization without forcing finalization.
        self._spawn_default_plane_material = material
        self._visual_materials[mat_name] = mat

    def set_ground_plane_visibility(self, visible: bool) -> None:
        """Set native ground rendering visibility while preserving collisions.

        Applies to native windows and cameras. The setting is retained until
        the ground is materialized, and does not control the Viser grid.
        NoRender stores the setting without accessing native visual resources.

        Args:
            visible: Whether the default ground plane is rendered.
        """
        self._spawn_default_plane_visibility = bool(visible)
        if self._default_plane is None or not self.has_native_renderer:
            return
        self._default_plane.set_visible(bool(visible))

    def set_texture_cache(
        self, key: str, texture: Union[torch.Tensor, List[torch.Tensor]]
    ) -> None:
        """Set the texture to the global texture cache.

        Args:
            key (str): The key of the texture.
            texture (Union[torch.Tensor, List[torch.Tensor]]): The texture data.
        """
        self._texture_cache[key] = texture

    def get_texture_cache(
        self, key: str | None = None
    ) -> torch.Tensor | list[torch.Tensor] | None:
        """Get the texture from the global texture cache.

        Args:
            key (str | None, optional): The key of the texture. If None, return None. Defaults to None.

        Returns:
            torch.Tensor | list[torch.Tensor] | None: The texture if found, otherwise None.
        """
        if key is None:
            return self._texture_cache

        if key not in self._texture_cache:
            logger.log_warning(f"Texture {key} not found in global texture cache.")
            return None
        return self._texture_cache[key]

    def get_asset(
        self, uid: str
    ) -> (
        Light
        | BaseSensor
        | Robot
        | RigidObject
        | VisualObject
        | RigidObjectGroup
        | DeformableObject
        | FluidObject
        | CableObject
        | Articulation
        | None
    ):
        """Get an asset by its UID.

        The asset can be a light, sensor, robot, visual object, rigid object, deformable,
        fluid, cable, or articulation.

        Args:
            uid (str): The UID of the asset.

        Returns:
            The asset instance if found, otherwise ``None``.
        """
        if uid in self._lights:
            return self._lights[uid]
        if uid in self._sensors:
            return self._sensors[uid]
        if uid in self._robots:
            return self._robots[uid]
        if uid in getattr(self, "_visual_objects", {}):
            return self._visual_objects[uid]
        if uid in self._rigid_objects:
            return self._rigid_objects[uid]
        if uid in self._rigid_object_groups:
            return self._rigid_object_groups[uid]
        if uid in self._deformable_objects:
            return self._deformable_objects[uid]
        if uid in self._fluid_objects:
            return self._fluid_objects[uid]
        if uid in getattr(self, "_cable_objects", {}):
            return self._cable_objects[uid]
        if uid in self._articulations:
            return self._articulations[uid]

        logger.log_warning(f"Asset {uid} not found.")
        return None

    _LIGHT_TYPE_MAP: dict[str, LightType] = {
        "point": LightType.POINT,
        "sun": LightType.SUN,
        "direction": LightType.DIRECTION,
        "spot": LightType.SPOT,
        "rect": LightType.RECT,
        "mesh": LightType.MESH,
    }
    _GLOBAL_LIGHT_TYPES: tuple[str, ...] = ("sun", "direction")

    def add_light(self, cfg: LightCfg) -> Light:
        """Create a light in the scene.

        Supports six light types: ``"point"``, ``"sun"``, ``"direction"``,
        ``"spot"``, ``"rect"``, and ``"mesh"``. See :class:`LightCfg` for
        type-specific configuration fields.

        .. attention::
            ``"sun"`` and ``"direction"`` lights are global scene lights
            (infinite-distance directional light sources). They are created
            as a single instance on the root environment, not batched per
            environment. All other types are created as per-environment
            batched lights.

        Args:
            cfg (LightCfg): Configuration for the light, including type, color,
                intensity, and type-specific properties.

        Returns:
            Light: The created light instance.

        Raises:
            RuntimeError: If the World has no native renderer.
            ValueError: If the light type is unsupported or a generated Scene
                path is reserved for a Gaussian companion.
        """
        self._require_native_renderer("Light creation")
        if cfg.uid is None:
            uid = "light"
            cfg.uid = uid
        else:
            uid = cfg.uid

        if uid in self._lights:
            logger.log_error(f"Light {uid} already exists.")

        light_type = self._LIGHT_TYPE_MAP.get(cfg.light_type)
        if light_type is None:
            supported = ", ".join(self._LIGHT_TYPE_MAP)
            raise ValueError(
                f"Unsupported light type {cfg.light_type!r}. "
                f"Supported types: {supported}."
            )

        if cfg.light_type == "mesh" and not cfg.mesh_path:
            logger.log_warning(
                f"Mesh light '{uid}' has no mesh_path set. "
                f"Use set_mesh() to assign a MeshObject."
            )
        if cfg.light_type == "rect" and (cfg.rect_width <= 0 or cfg.rect_height <= 0):
            logger.log_warning(
                f"Rect light '{uid}' has zero or negative dimensions "
                f"(width={cfg.rect_width}, height={cfg.rect_height})."
            )

        from dexsim.spawn import LightDesc

        scene = self._spawn_scene.builder.result
        global_light = cfg.light_type in self._GLOBAL_LIGHT_TYPES
        arena_names = ("default",) if global_light else self._spawn_scene.arena_names
        descriptors = [
            LightDesc(name=uid if global_light else f"{uid}_{i}", light_type=light_type)
            for i in range(len(arena_names))
        ]
        self._spawn_scene._require_unreserved_render_paths(
            arena_names, (descriptor.name for descriptor in descriptors)
        )
        handles = scene.add_lights(descriptors, arena_names=arena_names)
        try:
            batch_lights = Light(cfg=cfg, entities=handles, scene=scene)
        except Exception:
            scene.remove_lights(handles)
            raise

        self._lights[uid] = batch_lights
        self.notify_visualization_topology_changed()
        return batch_lights

    def get_light(self, uid: str) -> Light | None:
        """Get a light by its UID.

        Args:
            uid (str): The UID of the light.

        Returns:
            Light | None: The light instance if found, otherwise None.
        """
        if uid not in self._lights:
            logger.log_warning(f"Light {uid} not found.")
            return None
        return self._lights[uid]

    def get_light_uid_list(self) -> List[str]:
        """Get current light uid list

        Returns:
            List[str]: list of light uid.
        """
        return list(self._lights.keys())

    def _prepare_native_usd_gaussians(self, descriptors: Sequence[object]) -> bool:
        """Prepare parsed USD Gaussian visuals before native Spawn mutation."""
        if not any(_has_native_gaussian_renders(desc) for desc in descriptors):
            return False
        if self.sim_config.render_cfg.renderer == "no-render":
            from dexsim.spawn import GeometryType

            for desc in descriptors:
                desc.renders = [
                    render
                    for render in desc.renders
                    if render.geometry_type != GeometryType.GAUSSIAN_SPLAT
                ]
            return False
        if self.num_envs != 1:
            from dexsim.scene.objects import SpawnedRigidBody

            if not callable(
                getattr(SpawnedRigidBody, "get_gaussian_resource_ids", None)
            ):
                raise NotImplementedError(
                    "USD Gaussian arena replication requires a qualified DexSim "
                    "build with native companion cloning and resource-ID queries."
                )
        if self.sim_config.visualization.backend == "viser":
            raise NotImplementedError(
                "USD Gaussian visuals require native camera or window rendering."
            )
        if self.physics.name != "default":
            raise NotImplementedError(
                "USD Gaussian visuals currently require physics='default' in EmbodiChain."
            )
        if not self.sim_config.render_cfg.gaussian.enabled:
            raise ValueError(
                "USD Gaussian visuals require render_cfg.gaussian.enabled=True before World construction."
            )
        effective_config = getattr(self._world, "get_gaussian_effective_config", None)
        effective_data = effective_config() if callable(effective_config) else None
        if not effective_data or not effective_data["normalized"]["enabled"]:
            raise RuntimeError("The native renderer has Gaussian composition disabled.")
        renderer_type = self._world.get_renderer_type()
        effective_info = effective_data.get("effective", {})
        if "approach_available" in effective_info:
            if renderer_type not in (
                Renderer.HYBRID,
                Renderer.FASTRT,
                Renderer.OFFLINERT,
            ) or not effective_info.get("approach_available", False):
                raise NotImplementedError(
                    "USD Gaussian visuals require a supported ray-tracing renderer "
                    "(Hybrid, FastRT, or OfflineRT)."
                )
        elif renderer_type != Renderer.HYBRID:
            raise NotImplementedError(
                "DexSim USD Gaussian visuals currently require the Hybrid renderer."
            )
        render = self.sim_config.render_cfg
        if renderer_type == Renderer.HYBRID and "nrd" in (
            render.denoising.window,
            render.denoising.offscreen,
        ):
            raise ValueError("Hybrid standalone NRD omits Gaussian composition.")
        render._validate_gaussian_pipeline_modes(_renderer_name(renderer_type))
        if getattr(self, "_window_record_state", None) is not None:
            raise NotImplementedError(
                "Gaussian recording requires a managed Camera, not the native viewer recorder."
            )
        for sensor in self._sensors.values():
            self._validate_gaussian_camera(sensor.cfg, type(sensor))
        return True

    def add_usd(
        self,
        cfg: UsdImportCfg | str | None = None,
        file_path: str | None = None,
        *,
        name: str | None = None,
        pose: np.ndarray | None = None,
        robot_cfgs: dict[str, RobotCfg] | None = None,
        usd: UsdSourceCfg | None = None,
        asset_cfgs: (
            dict[str, RigidObjectCfg | ArticulationCfg | dict[str, Any]] | None
        ) = None,
    ) -> (
        UsdImportResult
        | dict[
            str,
            VisualObject
            | RigidObject
            | Articulation
            | Robot
            | DeformableObject
            | CableObject,
        ]
    ):
        """Declare a USD import through a validated configuration recipe.

        The returned mapping uses source resource keys; unique sources retain
        their prim paths. See :class:`UsdImportResult` for derived resource keys.
        Facades bind in place at ``prepare()``. Source selection, overrides and supported facade
        types are checked before native declaration. Backend materialization is
        validated at ``prepare()``;
        native creation failures do not promise rollback.

        Standard AssetRevision ZIPs are validated by the SDK and extracted
        into Spawn-owned files kept until scene teardown. Returned facade
        sources address the resolved USD; the caller's recipe is unchanged.
        Declare connected assets together so mounts, particle seams, collision
        filters and cable welds refer to the final runtime UIDs. For DexUniCHA
        use ``cfg.attachment_rest_lengths`` to set positive USD seam lengths
        in metres, keyed by the namespaced SDK attachment name.

        Native display of USD Gaussian references requires Default physics
        and Hybrid rendering. Multiple Arenas require SDK support for cloning
        Gaussian companions. NoRender omits Gaussian render resources.

        Args:
            cfg: Complete USD import recipe. A string retains the legacy name argument.
            file_path: Legacy source path; use ``cfg.source.file_path``.
            name: Legacy keyword spelling of the import name.
            pose: Legacy scene transform; use ``cfg.pose``.
            robot_cfgs: Legacy robot metadata; use ``cfg.robot_cfgs``.
            usd: Legacy source options; use ``cfg.source`` and ``cfg.namespace``.
            asset_cfgs: Legacy per-asset overrides; use ``cfg.asset_cfgs``.

        Returns:
            Source-path mapping of declared facades, including USD cables,
            and imported resource UIDs.
            Legacy argument forms retain the mutable asset dictionary result.
        """
        from .cfg.usd import _normalize_usd_import
        from .spawn.usd_import import _compile_usd_import

        if self.spawn_result is not None:
            raise RuntimeError(
                "add_usd() must be called before SimulationManager.prepare()."
            )
        legacy_result = not isinstance(cfg, UsdImportCfg)
        recipe = _normalize_usd_import(
            cfg,
            file_path=file_path,
            name=name,
            pose=pose,
            robot_cfgs=robot_cfgs,
            usd=usd,
            asset_cfgs=asset_cfgs,
        )
        recipe.validate_import()
        if recipe.source.file_path.lower().endswith(".zip"):
            from .spawn._usd_scene import _open_usd_scene_source

            recipe = self._spawn_scene._usd_source_files.enter_context(
                _open_usd_scene_source(recipe)
            )
        plan = _compile_usd_import(self, recipe)
        plan.source.materials = self._spawn_scene._resolve_materials(
            plan.source.materials
        )
        added = self._spawn_scene.builder.add_scene(
            plan.source, per_env=None if plan.native_gaussians else True
        )
        added_by_name = {item.name: item for item in added}
        assets = {}
        for source_path, kind, descriptor, facade in plan.declarations:
            if source_path in plan.source_visual_elements:
                facade._source_visual_elements = plan.source_visual_elements[
                    source_path
                ]
            self._spawn_scene.track(
                kind, descriptor.name, added_by_name[descriptor.name], facade=facade
            )
            registry = {
                "visual_object": self._visual_objects,
                "rigid_object": self._rigid_objects,
                "articulation": (
                    self._robots if isinstance(facade, Robot) else self._articulations
                ),
                "soft_object": self._deformable_objects,
                "cloth_object": self._deformable_objects,
                "cable_object": self._cable_objects,
            }[kind]
            registry[descriptor.name] = facade
            assets[source_path] = facade
        for sensor_cfg in plan.mounted_sensors:
            _, factory, legacy = _resolve_sensor_factory(
                sensor_cfg.sensor_type, self.SUPPORTED_SENSOR_TYPES
            )
            if legacy and isinstance(factory, type) and issubclass(factory, Camera):
                self.add_sensor(sensor_cfg)
            else:
                if not hasattr(self, "_pending_mounted_sensors"):
                    self._pending_mounted_sensors = {}
                self._pending_mounted_sensors[sensor_cfg.uid] = sensor_cfg
        self.notify_visualization_topology_changed()
        result = UsdImportResult(
            assets,
            resource_uids=plan.resource_uids,
            resource_types=plan.resource_types,
            constraint_uids=plan.constraint_uids,
            resource_source_paths=plan.resource_source_paths,
        )
        return dict(result) if legacy_result else result

    def _validate_visual_config(self, cfg: object) -> None:
        from .cfg.visuals import (
            GaussianSplatCfg,
            _visual_elements,
            _uses_descriptor_visuals,
        )

        if isinstance(cfg, RigidObjectCfg):
            cfg._normalize_visuals()
            cfg._validate_env_variants()

        groups = getattr(cfg, "link_visuals", {})
        values = getattr(cfg, "visuals", None)
        if values is not None:
            groups = {None: values}
        if (
            groups
            and not _uses_descriptor_visuals(cfg)
            and self.sim_config.visualization.backend == "viser"
        ):
            raise NotImplementedError(
                "Explicit visual composition is not yet supported by Viser; use native cameras or a native window."
            )
        has_gaussian = False
        gaussian_resources: list[GaussianSplatCfg] = []
        for elements in groups.values():
            for element in _visual_elements(elements) or ():
                if isinstance(element.representation, GaussianSplatCfg):
                    has_gaussian = True
                    gaussian_resources.append(element.representation)
        if not has_gaussian or self.sim_config.render_cfg.renderer == "no-render":
            return
        from dexsim import spawn as native_spawn
        from dexsim.scene import Scene
        from dexsim.models import GaussianSplat
        from dexsim.environment import Arena

        if (
            not hasattr(native_spawn, "GaussianSplatDesc")
            or not hasattr(Scene, "create_gaussian_splat_batch")
            or not hasattr(Scene, "clear_visual_meshes")
            or not hasattr(GaussianSplat, "apply_state_batch")
            or not hasattr(Arena, "load_gaussian_splat_with_attributes")
            or "color_gain"
            not in getattr(native_spawn.GaussianSplatDesc, "__dataclass_fields__", {})
            or "appearance"
            not in (getattr(GaussianSplat.apply_state_batch, "__doc__", "") or "")
            or any(
                not callable(getattr(self._world, name, None))
                for name in (
                    "get_gaussian_frame_status",
                    "get_gaussian_output_contract",
                    "get_gaussian_effective_config",
                )
            )
        ):
            raise RuntimeError(
                "Gaussian visuals require a qualified DexSim Spawn/Scene integration build."
            )
        if self.physics.name != "default" and not isinstance(cfg, VisualObjectCfg):
            raise NotImplementedError(
                "Gaussian replacements on physics objects require physics='default'."
            )
        if getattr(self, "_window_record_state", None) is not None:
            raise NotImplementedError(
                "Gaussian recording requires a managed Camera, not the native viewer recorder."
            )
        if not self.sim_config.render_cfg.gaussian.enabled:
            raise ValueError(
                "Gaussian visuals require render_cfg.gaussian.enabled=True before World construction."
            )
        if not self._world.get_gaussian_effective_config()["normalized"]["enabled"]:
            raise RuntimeError(
                "The native renderer has Gaussian composition disabled; configure it before World startup."
            )
        render = self.sim_config.render_cfg
        renderer_type = self._world.get_renderer_type()
        if renderer_type == Renderer.HYBRID and "nrd" in (
            render.denoising.window,
            render.denoising.offscreen,
        ):
            raise ValueError("Hybrid standalone NRD omits Gaussian composition.")
        render._validate_gaussian_pipeline_modes(_renderer_name(renderer_type))
        if render.gaussian.uses_ray_tracing:
            for resource in gaussian_resources:
                if resource.lod_path or resource.file_path.lower().endswith(".gsq"):
                    raise ValueError(
                        "Gaussian RTX approaches require flat, uncompressed .ply "
                        "assets without LoD sidecars."
                    )
        for sensor in self._sensors.values():
            self._validate_gaussian_camera(sensor.cfg, type(sensor))

    def _gaussian_supports_geometry_outputs(self) -> bool:
        """Whether the active DexSim SDK publishes Gaussian normal and mask AOVs."""
        effective_getter = getattr(self._world, "get_gaussian_effective_config", None)
        if callable(effective_getter):
            try:
                effective = effective_getter().get("effective", {})
                if "approach_available" in effective:
                    return bool(effective.get("approach_available", False))
            except Exception:
                pass
        return hasattr(dexsim, "GaussianSortMode")

    def _validate_gaussian_camera(
        self, cfg: object, sensor_factory: object = None
    ) -> None:
        if isinstance(cfg, StereoCameraCfg) or (
            isinstance(sensor_factory, type)
            and issubclass(sensor_factory, StereoCamera)
        ):
            raise NotImplementedError(
                "Gaussian capture metadata is currently qualified for Camera; StereoCamera is not yet supported."
            )
        if getattr(cfg, "independent_selection", False) and self.num_envs > 1:
            raise NotImplementedError(
                "Gaussian capture requires a single camera group. Disable "
                "independent_selection or use one environment."
            )
        if getattr(cfg, "enable_position", False):
            raise ValueError("Gaussian scenes do not support position camera outputs.")
        if any(getattr(cfg, name, False) for name in ("enable_mask", "enable_normal")):
            if not self._gaussian_supports_geometry_outputs():
                raise NotImplementedError(
                    "Gaussian mask and normal camera outputs require DexSim 0.7.0+."
                )
        if (
            getattr(cfg, "gaussian_sort_mode", "depth") == "radial"
            and self.sim_config.render_cfg.gaussian.uses_ray_tracing
        ):
            raise ValueError(
                "CameraCfg.gaussian_sort_mode='radial' requires Gaussian approach='splatting'."
            )

    def add_visual_object(self, cfg: VisualObjectCfg) -> VisualObject:
        """Declare a render-only asset, without physics or colliders.

        Args:
            cfg: Appearance and initial state. ``source=UsdSourceCfg(...)``
                selects a source USD object, including a Gaussian PLY reference;
                only its appearance is imported.

        Returns:
            The declared facade, bound after ``prepare()``.
        """
        cfg = deepcopy(cfg)
        if cfg.uid is None or cfg.uid in self.asset_uids:
            raise ValueError("Visual object requires a unique, nonempty UID.")
        self._validate_visual_config(cfg)
        path = _asset_file_path(cfg)
        source_elements = None
        if _is_usd_path(path):
            descriptor, materials = visual_desc_from_usd(cfg)
            source_elements = _source_visual_elements(descriptor)
            if self._prepare_native_usd_gaussians((descriptor,)):
                if cfg.visuals is not None:
                    raise NotImplementedError(
                        "USD-native Gaussian appearance cannot be replaced by visuals; "
                        "use a Mesh USD source with explicit GaussianSplatCfg visuals."
                    )
                descriptor.per_env = self.num_envs > 1
        else:
            descriptor, materials = visual_desc_from_cfg(cfg)
        visual = VisualObject(cfg, self.device)
        if source_elements is not None:
            visual._source_visual_elements = source_elements
        was_materialized = self.spawn_result is not None
        self._spawn_scene.declare(
            "visual_object", cfg.uid, descriptor, facade=visual, materials=materials
        )
        self._visual_objects[cfg.uid] = visual
        self.notify_visualization_topology_changed()
        if was_materialized:
            self.prepare()
        return visual

    def get_visual_object(self, uid: str) -> VisualObject | None:
        """Find a registered render-only object.

        Args:
            uid: Logical asset identifier.

        Returns:
            The visual object, or ``None`` if absent.
        """
        return getattr(self, "_visual_objects", {}).get(uid)

    def get_visual_object_uid_list(self) -> list[str]:
        """Return the registered render-only object identifiers.

        Returns:
            Identifiers in declaration order.
        """
        return list(getattr(self, "_visual_objects", {}))

    def add_rigid_object(
        self,
        cfg: RigidObjectCfg,
        *,
        validate_resolved: Callable[[RigidObjectCfg], None] | None = None,
    ) -> RigidObject:
        """Add a rigid object to the scene.

        Args:
            cfg (RigidObjectCfg): Configuration for the rigid object.
            validate_resolved: Optional check of the source-resolved config,
                run before declaring the object in Spawn.

        Returns:
            RigidObject: The added rigid object instance handle.
        """
        return self._declare_rigid_object(
            cfg, replace=False, validate_resolved=validate_resolved
        )

    def replace_rigid_object(self, cfg: RigidObjectCfg) -> RigidObject:
        """Replace a rigid object with the same UID in one preparation.

        The replacement uses its configured initial state and physical
        properties. Previously returned handles for this object must not be
        reused. Other scene objects retain their runtime state.

        Args:
            cfg: New configuration whose UID identifies an existing rigid object.

        Returns:
            The replacement object, ready for state access if the scene was
            already materialized.

        Raises:
            KeyError: If the UID does not identify an existing rigid object.

        Note:
            Replacement applies to all instances of the logical object. A
            backend preparation failure is propagated; this operation does
            not provide rollback of native resources.
        """
        return self._declare_rigid_object(cfg, replace=True)

    def replace_rigid_objects(
        self, cfgs: Sequence[RigidObjectCfg]
    ) -> list[RigidObject]:
        """Replace multiple existing rigid objects in one preparation.

        All UIDs and descriptors are checked before scene mutation. Returned
        facades follow input order and are ready after the single preparation
        when the scene was materialized. Run events needing the new objects
        after this call. Old replaced handles must be discarded; other objects
        retain their state. Native preparation failures do not roll back.

        Args:
            cfgs: Replacement configurations with distinct, existing UIDs.

        Returns:
            Replacement objects in input order, or an empty list for no input.

        Raises:
            ValueError: A UID is missing or duplicated, or translation fails.
            KeyError: A UID does not identify an existing rigid object.
        """
        return self._declare_rigid_objects(cfgs, replace=True)

    def _declare_rigid_object(
        self,
        cfg: RigidObjectCfg,
        *,
        replace: bool,
        validate_resolved: Callable[[RigidObjectCfg], None] | None = None,
    ) -> RigidObject:
        return self._declare_rigid_objects(
            [cfg], replace=replace, validate_resolved=validate_resolved
        )[0]

    def _declare_rigid_objects(
        self,
        cfgs: Sequence[RigidObjectCfg],
        *,
        replace: bool,
        validate_resolved: Callable[[RigidObjectCfg], None] | None = None,
    ) -> list[RigidObject]:
        """Translate the complete batch before changing the scene."""
        cfgs = [deepcopy(cfg) for cfg in cfgs]
        if not cfgs:
            return []
        seen: set[str] = set()
        for cfg in cfgs:
            uid = cfg.uid
            if uid is None:
                raise ValueError("Rigid object uid must be specified.")
            if uid in seen:
                raise ValueError(f"Duplicate rigid object uid {uid!r}.")
            seen.add(uid)
            if replace and uid not in self._rigid_objects:
                raise KeyError(f"Rigid object {uid!r} does not exist.")
            if not replace and uid in self._rigid_objects:
                raise ValueError(f"Rigid object {uid!r} already exists.")

        declarations = []
        for cfg in cfgs:
            self._validate_visual_config(cfg)
            source_path = _asset_file_path(cfg)
            source_elements = None
            if _is_usd_path(source_path):
                descriptor, materials = rigid_desc_from_usd(
                    cfg,
                    per_env=True,
                    newton_solver_type=self._active_newton_solver_type,
                )
                source_elements = _source_visual_elements(descriptor)
                if self._prepare_native_usd_gaussians((descriptor,)):
                    if cfg.visuals is not None:
                        raise NotImplementedError(
                            "USD-native Gaussian appearance cannot be replaced by visuals; "
                            "use a Mesh USD source with explicit GaussianSplatCfg visuals."
                        )
                    descriptor.per_env = self.num_envs > 1
            else:
                descriptor, materials = rigid_desc_from_cfg(
                    cfg,
                    per_env=True,
                    newton_solver_type=self._active_newton_solver_type,
                )
            if validate_resolved is not None:
                validate_resolved(cfg)
            rigid_obj = RigidObject(cfg=cfg, device=self.device)
            if source_elements is not None:
                rigid_obj._source_visual_elements = source_elements
            declarations.append((cfg.uid, descriptor, materials, rigid_obj))

        for uid, descriptor, _, _ in declarations:
            self._spawn_scene._validate_rigid_variants(descriptor)
            if replace:
                self._spawn_scene._require_removable(uid)
            else:
                self._spawn_scene._preflight_declaration("rigid_object", uid)
        self._spawn_scene._register_material_batches(item[2] for item in declarations)
        was_materialized = self.spawn_result is not None
        for uid, descriptor, materials, rigid_obj in declarations:
            if replace:
                self._forget_rigid_constraints(uid)
                self._spawn_scene.remove(uid)
            self._spawn_scene.declare("rigid_object", uid, descriptor, facade=rigid_obj)
            self._rigid_objects[uid] = rigid_obj
        self.notify_visualization_topology_changed()
        if was_materialized:
            self.prepare()
        return [item[3] for item in declarations]

    def add_fluid_object(self, cfg: FluidObjectCfg) -> FluidObject:
        """Declare a fixed-count Newton DFSPH fluid.

        Args:
            cfg: Fluid source, initial state, physical and render properties.

        Returns:
            A facade bound in place by ``prepare()``.
        """
        from dexsim.spawn import FluidDesc, FluidRenderMode, FluidMeshSurfaceRenderDesc
        from embodichain.lab.sim.spawn.descriptors import _pose_from_cfg

        if self.physics.name != "newton" or self.device.type != "cuda":
            raise NotImplementedError("Fluid objects require Newton on CUDA.")
        if (
            getattr(self, "_active_newton_solver_type", None) != "dexuni"
            or self.sim_config.physics_cfg.requires_grad
        ):
            raise NotImplementedError(
                "Fluid objects require non-differentiable DexUni."
            )
        if not getattr(self.physics, "supports_dexuni_fluids", False):
            raise NotImplementedError(
                "Fluid objects require a DexSim build supporting DexUniSolverCfg.sph_cfg."
            )
        if getattr(self, "_deformable_objects", {}):
            raise NotImplementedError("DexUni fluids cannot coexist with deformables.")
        if self.spawn_result is not None:
            raise NotImplementedError("Declare fluids before prepare().")
        if not isinstance(cfg, FluidObjectCfg):
            raise TypeError("Expected FluidObjectCfg.")
        cfg = cfg.copy()
        cfg.validate()
        cfg.__post_init__()
        if (
            self.sim_config.render_cfg.renderer == "hybrid"
            or SimulationManager._get_process_renderer() == "hybrid"
        ):
            raise NotImplementedError(
                "Newton fluid rendering requires renderer='fast-rt' or 'rt'. "
                "Hybrid does not publish the OptiX liquid geometry to its Vulkan primary surface. "
                "Use renderer='no-render' for physics-only runs. "
                "Select FastRT or OfflineRT before creating the first World; "
                "start a new process if Hybrid is already initialized."
            )
        if cfg.render.mode == "none" and self.has_native_renderer:
            raise NotImplementedError(
                "Fluid mode='none' currently requires renderer='no-render'."
            )
        if not cfg.uid or cfg.uid in self.asset_uids:
            raise ValueError(
                "Fluid uid must be nonempty and unique across scene assets."
            )
        for other in self._fluid_objects.values():
            if (cfg.density, cfg.particle_spacing) != (
                other.cfg.density,
                other.cfg.particle_spacing,
            ):
                raise ValueError("All fluids must share density and particle_spacing.")
        configured = self.sim_config.physics_cfg.solver_cfg
        configured = (
            configured.get("sph_cfg")
            if isinstance(configured, Mapping)
            else getattr(configured, "sph_cfg", None)
        )
        from dexsim.engine.newton_physics import DexUniSolverCfg

        # Query defaults through the supported DexUni composition, not a
        # standalone fluid solver configuration.
        defaults = DexUniSolverCfg(sph_cfg={"sph_method": "dfsph"}).sph_cfg
        for key, value in (
            ("rest_density", cfg.density),
            ("particle_diameter", cfg.particle_spacing),
        ):
            existing = (
                configured.get(key)
                if isinstance(configured, Mapping)
                else getattr(configured, key, None)
            )
            if (
                existing is not None
                and not np.isclose(existing, getattr(defaults, key), rtol=1e-7, atol=0)
                and not np.isclose(existing, value, rtol=1e-7, atol=0)
            ):
                raise ValueError(
                    f"Fluid {key} conflicts with solver_cfg.sph_cfg.{key}."
                )
        self._spawn_scene._preflight_declaration("fluid_object", cfg.uid)
        points = cfg.spawn.sample(cfg.particle_spacing)
        pose = _pose_from_cfg(cfg)
        if cfg.spawn.reference_uid is not None:
            reference = self._rigid_objects.get(cfg.spawn.reference_uid)
            if reference is None:
                raise ValueError(
                    "Fluid reference_uid must name an already declared rigid object."
                )
            pose = _pose_from_cfg(reference.cfg) @ pose
        mesh_surface = FluidMeshSurfaceRenderDesc(**cfg.render.mesh_surface)
        material = None
        if self.has_native_renderer and cfg.render.material is not None:
            material_cfg = cfg.render.material.copy()
            material_cfg.uid = f"{cfg.uid}_fluid_material"
            material = self.create_visual_material(material_cfg).inst.mat
        descriptor = FluidDesc(
            name=cfg.uid,
            positions=points,
            pose=pose,
            density=cfg.density,
            particle_spacing=cfg.particle_spacing,
            particle_radius=cfg.particle_radius,
            render_radius=cfg.render.render_radius,
            render_mode=FluidRenderMode(
                "particles" if cfg.render.mode == "none" else cfg.render.mode
            ),
            mesh_surface=mesh_surface,
            render_material=material,
            per_env=True,
        )
        fluid = FluidObject(cfg, self.device)
        fluid._initialize_spawn_source(
            points, pose[:3, :3], on_write=self._invalidate_fluid_state
        )
        self._spawn_scene.declare("fluid_object", cfg.uid, descriptor, facade=fluid)
        selectors = (
            "mujoco_articulations",
            "mujoco_articulation_paths",
            "mujoco_joints",
        )
        solver_cfg = self.sim_config.physics_cfg.solver_cfg
        if not getattr(self, "_fluid_joint_ownership_control", None) and all(
            (
                solver_cfg.get(name)
                if isinstance(solver_cfg, Mapping)
                else getattr(solver_cfg, name, None)
            )
            is None
            for name in selectors
        ):
            from embodichain.lab.sim._runtime_controls import _DexUniAllJointOwnership

            self._fluid_joint_ownership_control = _DexUniAllJointOwnership()
            self.add_runtime_control(self._fluid_joint_ownership_control)
        self._fluid_objects[cfg.uid] = fluid
        self.notify_visualization_topology_changed()
        return fluid

    def _invalidate_fluid_state(self, env_ids: Sequence[int] | None = None) -> None:
        self.physics.invalidate_fluid_state(env_ids=env_ids)
        if self._render_state_published is not None:
            self._render_state_published = False

    def get_fluid_object(self, uid: str) -> FluidObject | None:
        """Return the fluid registered under ``uid``, or None."""
        return self._fluid_objects.get(uid)

    def get_fluid_diagnostics(self, uid: str) -> dict[str, object]:
        """Return detached diagnostics for a prepared fluid without stepping."""
        fluid = self._fluid_objects[uid]
        if fluid.is_declared:
            raise RuntimeError("Fluid diagnostics require prepare().")
        return self.physics.fluid_diagnostics(fluid)

    def _require_cable_declaration(self) -> None:
        """Check the shared runtime requirements for declaring cables."""
        if not self.physics.supports_cables:
            raise NotImplementedError("Cable objects require the Newton backend.")
        if self.device.type != "cuda":
            raise NotImplementedError("Cable objects require a CUDA device.")
        if self._active_newton_solver_type != "dexuni":
            raise NotImplementedError(
                "Cable objects require the DexUni solver (solver_type='dexuni')."
            )
        if self.sim_config.physics_cfg.requires_grad:
            raise NotImplementedError(
                "Cable objects do not support requires_grad=True."
            )
        if self.spawn_result is not None:
            raise NotImplementedError(
                "Declare cable objects before scene finalization."
            )

    def add_cable_object(self, cfg: CableObjectCfg) -> CableObject:
        """Declare a cable before ``prepare()`` using DexSim's public Spawn API.

        Args:
            cfg: Typed cable geometry, four-mode material and visual configuration.

        Returns:
            A declared facade whose data becomes available after ``prepare()``.

        Raises:
            NotImplementedError: Backend/device/solver/gradient mode is unsupported,
                or the physical scene has already been finalized.
            ValueError: Required configuration or the asset UID is invalid.
        """
        if not isinstance(cfg, CableObjectCfg):
            raise TypeError("Cable objects require CableObjectCfg.")
        self._require_cable_declaration()
        descriptor, materials = cable_desc_from_cfg(cfg, per_env=True)
        if descriptor.name in self.asset_uids or descriptor.name in self._spawn_scene:
            raise ValueError(
                f"Scene asset uid is already declared: {descriptor.name!r}."
            )
        cable = CableObject(cfg, device=self.device)
        self._spawn_scene.declare(
            "cable_object",
            descriptor.name,
            descriptor,
            facade=cable,
            materials=materials,
        )
        self._cable_objects[descriptor.name] = cable
        self.notify_visualization_topology_changed()
        return cable

    def get_cable_object(self, uid: str) -> CableObject | None:
        """Return a cable by simulation UID, or None when absent.

        Args:
            uid: Declared cable simulation UID.

        Returns:
            The existing facade, including before it is Spawn-bound.
        """
        return getattr(self, "_cable_objects", {}).get(uid)

    def get_cable_object_uid_list(self) -> list[str]:
        """Return cable UIDs in declaration order."""
        return list(getattr(self, "_cable_objects", {}))

    def _require_deformable_connection_scene(self, *, allow_cha: bool = False) -> None:
        solver_type = self._active_newton_solver_type
        if (
            not self.is_newton_backend
            or (
                solver_type != "dexuni"
                and not (allow_cha and solver_type == "dexunicha")
            )
            or self.device.type != "cuda"
            or self.sim_config.physics_cfg.requires_grad
        ):
            raise NotImplementedError(
                "Deformable connections require non-gradient DexUni on CUDA."
            )
        if self._spawn_scene.builder.is_finalized:
            raise RuntimeError(
                "Declare deformable connections before SimulationManager.prepare()."
            )

    def add_deformable_attachment(self, cfg: DeformableAttachmentCfg) -> None:
        """Declare a finite body/link mount or ordered particle-pair seam.

        Args:
            cfg: Connection between already declared arena-local endpoints.
        """
        from .cfg.attachments import _require_attachment_solver

        self._require_deformable_connection_scene(allow_cha=True)
        cfg.validate()
        self._spawn_scene._require_available_uid(cfg.uid)
        if cfg.uid in self.asset_uids:
            raise ValueError(f"Attachment UID {cfg.uid!r} is already in use.")
        descriptor = cfg._descriptor()
        _require_attachment_solver(self._active_newton_solver_type, descriptor)
        self._spawn_scene.builder.add_attachment(descriptor)

    def add_deformable_control(
        self, cfg: ParticleCurveDriveCfg | ParticleSeamReleaseCfg
    ) -> tuple[ParticleCurveDriveControl | ParticleSeamReleaseControl, ...]:
        """Register a named seam-release or curve-drive control in every arena.

        Args:
            cfg: Control parameters and local endpoint or attachment UIDs.

        Returns:
            The native controls in environment order. Command them between updates.
        """
        self._require_deformable_connection_scene()
        cfg.validate()
        if not isinstance(cfg.uid, str) or not cfg.uid or "/" in cfg.uid:
            raise ValueError("A deformable control needs an arena-local UID.")
        if cfg.uid in self._deformable_controls:
            raise ValueError(f"Duplicate deformable control UID {cfg.uid!r}.")
        controls = self.add_runtime_control(lambda arena, _: cfg._control(arena))
        self._deformable_controls[cfg.uid] = controls
        return controls

    def get_deformable_controls(
        self, uid: str, env_ids: Sequence[int] | torch.Tensor | None = None
    ) -> tuple[ParticleCurveDriveControl | ParticleSeamReleaseControl, ...]:
        """Look up a declared control for selected environments in caller order.

        Args:
            uid: Deformable control UID.
            env_ids: Selected environment indices, or all environments.

        Returns:
            Independently addressable controls exposing the native set_progress method.
        """
        from .common import _validated_env_ids

        controls = self._deformable_controls[uid]
        return tuple(controls[i] for i in _validated_env_ids(env_ids, len(controls)))

    def add_deformable_object(self, cfg: DeformableObjectCfg) -> DeformableObject:
        """Declare a volume or surface deformable in the scene.

        Deformables are DexSim typed particle sets owned by the Newton
        Spawn scene. The Default backend is intentionally unsupported.

        Args:
            cfg: Volume- or surface-deformable configuration.

        Returns:
            The declared deformable facade.

        Raises:
            NotImplementedError: If the active backend or device cannot host
                the requested deformable type.
            ValueError: If the discriminator or UID is invalid.
        """
        cfg = deepcopy(cfg)
        deformable_type = cfg.deformable_type
        if deformable_type == "volume":
            supported = self.physics.supports_volume_deformables
        elif deformable_type == "surface":
            supported = self.physics.supports_surface_deformables
        else:
            raise ValueError(
                f"Unsupported deformable_type {deformable_type!r}; expected "
                "'volume' or 'surface'."
            )
        if not supported:
            raise NotImplementedError(
                "EmbodiChain deformable objects require the Newton backend; "
                f"the {self.physics.name} backend does not support them."
            )
        if self.device.type != "cuda":
            raise NotImplementedError(
                "Newton deformable particle sets currently require a CUDA device."
            )
        solver_type = self._active_newton_solver_type
        if solver_type == "dexuni" and getattr(self, "_fluid_objects", {}):
            raise NotImplementedError("DexUni fluids cannot coexist with deformables.")
        supported_solvers = {"dexuni", "dexunicha", "xpbd", "semi_implicit", "vbd"}
        if solver_type in {"mujoco_warp", "featherstone"}:
            raise NotImplementedError(
                f"Newton solver {solver_type!r} does not support deformable particle sets."
            )
        physics_cfg = self.sim_config.physics_cfg
        if solver_type not in supported_solvers:
            from dexsim.engine.newton_physics import (
                ProviderNewtonSolverCfg,
                RegisteredNewtonSolverCfg,
            )

            native_config = getattr(
                getattr(getattr(self, "_world_config", None), "newton_cfg", None),
                "solver_cfg",
                physics_cfg.solver_cfg,
            )
            external = (
                isinstance(native_config, ProviderNewtonSolverCfg)
                and native_config.solver_type == "provider"
            ) or (
                isinstance(native_config, RegisteredNewtonSolverCfg)
                and solver_type
                not in {
                    "dexuni",
                    "mujoco_warp",
                    "xpbd",
                    "semi_implicit",
                    "featherstone",
                    "vbd",
                }
            )
            if not external:
                raise NotImplementedError(
                    f"Newton solver {solver_type!r} does not support deformable "
                    "particle sets; select a particle solver or an external Provider."
                )
            # Finalized particle-kind/device support is validated by the SDK
            # from the Provider's actual capabilities, not its registered name.
        if isinstance(physics_cfg, NewtonPhysicsCfg) and physics_cfg.requires_grad:
            raise NotImplementedError(
                "Newton deformable state mutation is unavailable when "
                "requires_grad=True."
            )
        if self.spawn_result is not None:
            raise NotImplementedError(
                "DexSim Spawn does not yet support adding deformables after "
                "finalization."
            )

        uid = cfg.uid
        if uid is None:
            raise ValueError("Deformable object uid must be specified.")
        if uid in self._deformable_objects:
            raise ValueError(f"Deformable object {uid!r} already exists.")

        backend_implementations = _DEFORMABLE_BACKEND_IMPLEMENTATIONS.get(
            self.physics.name
        )
        if not backend_implementations:
            raise NotImplementedError(
                f"No deformable implementation is registered for the "
                f"{self.physics.name} backend."
            )

        config_cls, object_cls, descriptor_factory, spawn_kind = (
            backend_implementations[deformable_type]
        )
        if isinstance(cfg, VolumeDeformableObjectCfg) and isinstance(
            cfg.model, MaterialPointModelCfg
        ):
            from .spawn.descriptors import material_point_desc_from_cfg
            from dexsim.engine.newton_physics import DexUniSolverCfg

            if solver_type != "dexuni":
                raise NotImplementedError(
                    "The material point integration requires DexUni."
                )
            if "particle_options" not in DexUniSolverCfg.__dataclass_fields__:
                raise NotImplementedError(
                    "Material-point volumes require a DexSim build with DexUni MJMPM support."
                )
            descriptor_factory = material_point_desc_from_cfg
            spawn_kind = "material_points"
        if not isinstance(cfg, config_cls):
            raise TypeError(
                f"A {deformable_type} deformable requires "
                f"{config_cls.__name__}, got {type(cfg).__name__}."
            )
        if cfg.source is not None:
            from .spawn.usd import _deformable_desc_from_usd

            descriptor, materials = _deformable_desc_from_usd(
                cfg, newton_solver_type=solver_type
            )
        elif isinstance(cfg, SurfaceDeformableObjectCfg):
            descriptor, materials = descriptor_factory(
                cfg, per_env=True, newton_solver_type=solver_type
            )
        else:
            descriptor, materials = descriptor_factory(cfg, per_env=True)
        if isinstance(cfg.model, MaterialPointModelCfg):
            surface = (cfg.model.render or {}).get("material")
            if surface is not None and self.has_native_renderer:
                material = self.create_visual_material(
                    VisualMaterialCfg(uid=f"{uid}_surface", **surface)
                )
                descriptor.render_material = material.mat.get_inst()
        if (
            isinstance(cfg.model, MaterialPointModelCfg)
            and cfg.model.cohesion is not None
        ):
            from .objects.deformable._cohesion import (
                _CuttableMaterialControl,
                _validate_cohesion,
            )

            options = _validate_cohesion(cfg.model.cohesion)
            controls = self.add_runtime_control(
                lambda arena, index: _CuttableMaterialControl(
                    arena, index, descriptor, options
                )
            )
            if not hasattr(self, "_material_point_cuts"):
                self._material_point_cuts = {}
            self._material_point_cuts[uid] = controls
        deformable = object_cls(
            cfg,
            device=self.device,
        )
        self._spawn_scene.declare(
            spawn_kind,
            uid,
            descriptor,
            facade=deformable,
            materials=materials,
        )
        self._deformable_objects[uid] = deformable
        self.notify_visualization_topology_changed()
        return deformable

    def get_rigid_object(self, uid: str) -> RigidObject | None:
        """Get a rigid object by its unique ID.

        Args:
            uid (str): The unique ID of the rigid object.

        Returns:
            RigidObject | None: The rigid object instance if found, otherwise None.
        """
        if uid not in self._rigid_objects:
            logger.log_warning(f"Rigid object {uid} not found.")
            return None
        return self._rigid_objects[uid]

    def get_deformable_object(self, uid: str) -> DeformableObject | None:
        """Get a deformable object by its unique ID."""
        if uid not in self._deformable_objects:
            logger.log_warning(f"Deformable object {uid} not found.")
            return None
        return self._deformable_objects[uid]

    def get_rigid_object_uid_list(self) -> List[str]:
        """Get current rigid body uid list

        Returns:
            List[str]: list of rigid body uid.
        """
        return list(self._rigid_objects.keys())

    @staticmethod
    def _normalize_env_ids(
        env_ids: Sequence[int] | torch.Tensor | None,
        num_envs: int,
    ) -> list[int]:
        """Normalize an ``env_ids`` spec to a plain ``list[int]``.

        Accepts ``None`` (-> all envs), a ``torch.Tensor`` (as passed by the
        :class:`EventManager`), or any ``Sequence[int]``, and returns a list of
        Python ints. Normalizing here keeps the per-arena constraint names clean
        (e.g. ``"weld_0"`` rather than relying on a tensor's string form) and
        avoids depending on implicit tensor-to-int conversions downstream.

        Args:
            env_ids: None, a tensor, or a sequence of ints.
            num_envs: Total number of arenas (used when env_ids is None).

        Returns:
            A list of int env indices.
        """
        from .common import _validated_env_ids

        if isinstance(env_ids, torch.Tensor) and env_ids.ndim != 1:
            raise ValueError("Constraint env_ids must be a vector.")
        return _validated_env_ids(env_ids, num_envs)

    @property
    def rigid_constraints(self) -> Mapping[str, RigidConstraint]:
        """All declared constraints, including inactive ones, keyed by UID."""
        return MappingProxyType(self._constraints)

    def add_rigid_constraint(self, cfg: RigidConstraintCfg) -> RigidConstraint:
        """Declare a fixed constraint and return its stable batch.

        Declare after the endpoints and before :meth:`prepare`. Adding a new
        pair to a prepared scene may require a physical topology rebuild.

        Args:
            cfg: Endpoints, initial frames and initial activation.

        Returns:
            The scene-owned constraint. It stays registered while detached.
        """
        return self._register_rigid_constraint(cfg, on_demand=False)

    def _register_rigid_constraint(
        self, cfg: RigidConstraintCfg, *, on_demand: bool
    ) -> RigidConstraint:
        """Register a declaration or a new endpoint pair for a legacy create call."""
        self._require_open()
        if not self.physics.supports_rigid_constraints:
            raise NotImplementedError(
                f"The {self.physics.name} solver does not support rigid constraints."
            )
        cfg._validate_for_scene(self.num_envs)
        previous = self._constraints.get(cfg.name)
        if previous is not None:
            if not on_demand:
                raise RuntimeError(f"Constraint {cfg.name!r} already exists.")
            if (
                not previous._on_demand
                or not previous.is_bound
                or previous._has_active()
            ):
                if previous._matches_endpoints(cfg):
                    raise ValueError(
                        f"Constraint {cfg.name!r} is registered with different Newton solver parameters."
                    )
                raise ValueError(
                    f"Constraint {cfg.name!r} is registered for different endpoints."
                )

        def endpoint(uid: str, link: str | None) -> RigidObject | Articulation:
            if link is None:
                obj = self._rigid_objects.get(uid)
            else:
                obj = self._robots.get(uid) or self._articulations.get(uid)
            if obj is None or obj.num_instances != self.num_envs:
                raise RuntimeError(
                    f"Constraint {cfg.name!r} requires an endpoint {uid!r} in every arena."
                )
            if link is not None:
                if obj.is_spawn_bound:
                    names = obj.link_names
                else:
                    self._spawn_scene.resolve_sources()
                    desc = next(
                        item
                        for item in self._spawn_scene.builder.articulations
                        if item.name == uid
                    )
                    names = [item.name for item in desc.links]
                if link not in names:
                    raise ValueError(f"Unknown constraint link {link!r} on {uid!r}.")
            return obj

        cfg = cfg.copy()
        first = endpoint(cfg.rigid_object_a_uid, cfg.link_name_a)
        second = endpoint(cfg.rigid_object_b_uid, cfg.link_name_b)
        if previous is not None:
            self.delete_rigid_constraint(cfg.name)
        view = self.physics._create_constraint_view(cfg, first, second)
        constraint = RigidConstraint(
            cfg=cfg,
            rigid_object_a=first,
            rigid_object_b=second,
            device=self.device,
            manager=self,
            view=view,
            on_demand=on_demand,
        )
        self._constraints[cfg.name] = constraint
        if self._spawn_scene.builder.is_finalized:
            try:
                self.prepare()
            except Exception:
                self.delete_rigid_constraint(cfg.name)
                raise
        return constraint

    def declare_rigid_constraint(self, cfg: RigidConstraintCfg) -> RigidConstraint:
        """Reserve a named pair before preparation. Repeated matching reservations are safe.

        Args:
            cfg: Constraint declaration.

        Returns:
            The existing or newly declared constraint.
        """
        existing = self._constraints.get(cfg.name)
        if existing is not None:
            cfg._validate_for_scene(self.num_envs)
            if not existing._matches_endpoints(cfg):
                raise ValueError(
                    f"Constraint {cfg.name!r} is registered for different endpoints."
                )
            if not existing._matches_solver_params(cfg, allow_omitted=False):
                raise ValueError(
                    f"Constraint {cfg.name!r} is registered with different Newton solver parameters."
                )
            return existing
        if self._spawn_scene.builder.is_finalized:
            raise RuntimeError("Declare rigid constraints before prepare().")
        return self.add_rigid_constraint(cfg)

    def create_rigid_constraint(
        self,
        cfg: RigidConstraintCfg,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> RigidConstraint:
        """Activate selected arenas using the original on-demand API.

        The first call selects the active arenas. Its ``enabled`` flag defines
        the reset default. Once all arenas are released, an on-demand name
        can be reused for a different pair. Explicit declarations keep their pair.

        Args:
            cfg: Constraint endpoints and frames for this activation. An
                omitted B frame captures the current offset, including frame A.
            env_ids: Distinct arena indices, or all arenas when omitted.

        Returns:
            The persistent batch. Already active selections raise before mutation.
        """
        if not self.physics.supports_rigid_constraints:
            raise NotImplementedError(
                f"The {self.physics.name} solver does not support rigid constraints."
            )
        ids = self._normalize_env_ids(env_ids, self.num_envs)
        existing = self._constraints.get(cfg.name)
        if not ids:
            return existing or RigidConstraint(
                cfg, [None] * self.num_envs, device=self.device
            )
        if (
            existing is not None
            and existing._matches_endpoints(cfg)
            and existing._matches_solver_params(cfg, allow_omitted=True)
        ):
            cfg._validate_for_scene(self.num_envs)
            if existing._active_env_ids(ids):
                raise RuntimeError(
                    f"Constraint {cfg.name!r} already exists in selected arenas."
                )
            constraint = existing
        else:
            constraint = self._register_rigid_constraint(cfg, on_demand=True)
        try:
            if not constraint.is_bound:
                self.prepare()
            constraint._activate(constraint._indices(ids), cfg, capture=False)
        except Exception:
            if constraint is not existing:
                self.delete_rigid_constraint(cfg.name)
            raise
        return constraint

    def remove_rigid_constraint(
        self, name: str, env_ids: Sequence[int] | torch.Tensor | None = None
    ) -> bool:
        """Release selected arenas and retain the pair for future activations.

        Args:
            name: Constraint name.
            env_ids: Arena indices, or all when omitted.

        Returns:
            False for an unknown or wholly inactive constraint.
        """
        constraint = self.get_rigid_constraint(name)
        if constraint is None:
            return False
        constraint.detach(env_ids)
        return True

    def delete_rigid_constraint(self, name: str) -> bool:
        """Release all arenas and permanently unregister a constraint.

        Args:
            name: Constraint name.

        Returns:
            Whether the declaration existed.
        """
        constraint = self._constraints.get(name)
        if constraint is None:
            return False
        constraint._close()
        del self._constraints[name]
        return True

    def get_rigid_constraint(
        self, name: str, *, include_inactive: bool = False
    ) -> RigidConstraint | None:
        """Look up an active batch or optionally a dormant declaration.

        Args:
            name: Constraint name.
            include_inactive: Include never-activated and fully released batches.

        Returns:
            The registered batch if it matches the selection.
        """
        constraint = self._constraints.get(name)
        if constraint is not None and (include_inactive or constraint._has_active()):
            return constraint
        return None

    def get_rigid_constraint_uid_list(
        self, *, include_inactive: bool = False
    ) -> list[str]:
        """List constraint names in declaration order.

        Args:
            include_inactive: Include dormant declarations.

        Returns:
            Names of matching constraints.
        """
        return [
            name
            for name, c in self._constraints.items()
            if include_inactive or c._has_active()
        ]

    def _forget_rigid_constraints(self, uid: str) -> None:
        for name, constraint in tuple(getattr(self, "_constraints", {}).items()):
            if uid in (
                constraint.cfg.rigid_object_a_uid,
                constraint.cfg.rigid_object_b_uid,
            ):
                self.delete_rigid_constraint(name)

    def _reset_rigid_constraints(
        self, env_ids: Sequence[int] | None, excluded: set[str]
    ) -> None:
        for constraint in self._constraints.values():
            cfg = constraint.cfg
            if (
                cfg.rigid_object_a_uid not in excluded
                or cfg.rigid_object_b_uid not in excluded
            ):
                constraint.reset(env_ids)

    def get_deformable_object_uid_list(self) -> List[str]:
        """Return all deformable object UIDs in declaration order."""
        return list(self._deformable_objects.keys())

    def add_rigid_object_group(self, cfg: RigidObjectGroupCfg) -> RigidObjectGroup:
        """Add a rigid object group to the scene.

        Args:
            cfg (RigidObjectGroupCfg): Configuration for the rigid object group.

        Returns:
            The stable Group facade. During initial scene construction it is
            bound to Spawn handles by :meth:`prepare`.
        """
        from .cfg.visuals import _file_visual_binding_elements, _uses_descriptor_visuals

        if isinstance(cfg.rigid_objects, dict) and any(
            (
                getattr(member, "visuals", None) is not None
                and not _uses_descriptor_visuals(member)
            )
            or _file_visual_binding_elements(member) is not None
            for member in cfg.rigid_objects.values()
        ):
            raise NotImplementedError(
                "RigidObjectGroup visual composition is not supported; declare individual RigidObjects."
            )

        if not self.physics.supports_rigid_object_group:
            raise NotImplementedError(
                f"The {self.physics.name} backend does not support rigid object groups."
            )
        uid = cfg.uid
        if uid is None:
            raise ValueError("Rigid object group uid must be specified.")
        if uid in self._rigid_object_groups:
            raise ValueError(f"Rigid object group {uid!r} already exists.")
        if cfg.body_type == "static":
            raise ValueError("Rigid object group cannot be static.")
        if not cfg.rigid_objects:
            raise ValueError("Rigid object group must contain at least one object.")

        actor_type = {
            "dynamic": ActorType.DYNAMIC,
            "kinematic": ActorType.KINEMATIC,
        }[cfg.body_type]
        self._spawn_scene._preflight_declaration("rigid_object_group", uid)
        descriptors = []
        material_batches = []
        for index, member in enumerate(cfg.rigid_objects.values()):
            member_cfg = deepcopy(member)
            member_cfg.uid = f"{uid}__member_{index}"
            member_cfg.body_type = cfg.body_type
            source_path = _asset_file_path(member_cfg)
            if _is_usd_path(source_path):
                descriptor, materials = rigid_desc_from_usd(
                    member_cfg,
                    per_env=True,
                    newton_solver_type=self._active_newton_solver_type,
                )
            else:
                descriptor, materials = rigid_desc_from_cfg(
                    member_cfg,
                    per_env=True,
                    newton_solver_type=self._active_newton_solver_type,
                )
            if descriptor.physics is None:
                raise ValueError(
                    f"Rigid object group member {index} has no rigid-body physics."
                )
            descriptor.physics.actor_type = actor_type
            self._spawn_scene._validate_rigid_variants(descriptor)
            self._spawn_scene._require_available_uid(descriptor.name)
            material_batches.append(materials)
            descriptors.append(descriptor)

        group = RigidObjectGroup(
            cfg,
            device=self.device,
        )

        was_materialized = self.spawn_result is not None
        self._spawn_scene._register_material_batches(material_batches)
        self._spawn_scene.declare(
            "rigid_object_group",
            uid,
            tuple(descriptors),
            facade=group,
        )
        self._rigid_object_groups[uid] = group
        self.notify_visualization_topology_changed()
        if was_materialized:
            self.prepare()
        return group

    def get_rigid_object_group(self, uid: str) -> RigidObjectGroup | None:
        """Get a rigid object group by its unique ID.

        Args:
            uid (str): The unique ID of the rigid object group.

        Returns:
            RigidObjectGroup | None: The rigid object group instance if found, otherwise None.
        """
        if uid not in self._rigid_object_groups:
            logger.log_warning(f"Rigid object group {uid} not found.")
            return None
        return self._rigid_object_groups[uid]

    def get_rigid_object_group_uid_list(self) -> List[str]:
        """Get current rigid body group uid list

        Returns:
            List[str]: list of rigid body group uid.
        """
        return list(self._rigid_object_groups.keys())

    @cached_property
    def arena_offsets(self) -> torch.Tensor:
        """Get the arena offsets for all arenas.

        Returns:
            torch.Tensor: The arena offsets of shape (num_arenas, 3).
        """
        env_list = [self._env] if len(self._arenas) == 0 else self._arenas
        arena_offsets = torch.zeros(
            (len(env_list), 3), dtype=torch.float32, device=self.device
        )
        for i, env in enumerate(env_list):
            arena_position = env.get_root_node().get_world_pose()[:3, 3]
            arena_offsets[i] = torch.tensor(
                arena_position, dtype=torch.float32, device=self.device
            )
        return arena_offsets

    def has_non_static_rigid_object(self) -> bool:
        """Check if there is any non-static rigid object in the simulation.

        Returns:
            bool: True if there is at least one non-static rigid object, False otherwise.
        """
        for rigid_obj in self._rigid_objects.values():
            if rigid_obj.body_type != "static":
                return True

        if len(self._rigid_object_groups) > 0:
            return True

        return False

    def add_articulation(
        self,
        cfg: ArticulationCfg,
    ) -> Articulation:
        """Add an articulation to the scene.

        Args:
            cfg (ArticulationCfg): Configuration for the articulation.

        Returns:
            Articulation: The added articulation instance handle.
        """
        uid = cfg.uid
        if uid is None:
            source_path = _asset_file_path(cfg)
            if source_path is None:
                raise ValueError(
                    "Articulation configuration must provide fpath when uid "
                    "is not specified."
                )
            uid = os.path.splitext(os.path.basename(source_path))[0]
            cfg.uid = uid
        if uid in self._articulations:
            raise ValueError(f"Articulation {uid!r} already exists.")

        was_materialized = self.spawn_result is not None
        articulation = self._declare_spawn_articulation(cfg, Articulation)
        self._articulations[uid] = articulation
        if was_materialized:
            self.prepare()
        return articulation

    def get_articulation(self, uid: str) -> Articulation | None:
        """Get an articulation by its unique ID.

        Args:
            uid (str): The unique ID of the articulation.

        Returns:
            Articulation | None: The articulation instance if found, otherwise None.
        """
        if uid not in self._articulations:
            logger.log_warning(f"Articulation {uid} not found.")
            return None
        return self._articulations[uid]

    def get_articulation_uid_list(self) -> List[str]:
        """Get current articulation uid list

        Returns:
            List[str]: list of articulation uid.
        """
        return list(self._articulations.keys())

    def add_robot(self, cfg: RobotCfg | RobotPresetCfg) -> Robot | None:
        """Add a Robot to the scene.

        Args:
            cfg: A concrete robot configuration or a replace-only backend
                preset. Presets are resolved from ``physics_cfg`` before the
                robot is declared. Mounted cameras are created only when
                ``cfg.enable_sensor`` is True and attach during preparation.

        USD robots with internal scene constraints must be declared before
        `prepare()` on the Default backend.

        Returns:
            Robot | None: The added robot instance handle, or None if failed.
        """
        if not self.physics.supports_robot:
            logger.log_error(
                f"Robot support is not enabled for the "
                f"{self.physics.name} backend yet.",
                error_type=NotImplementedError,
            )

        if isinstance(cfg, RobotPresetCfg):
            cfg = cfg.resolve(
                self.sim_config.physics_cfg,
                newton_solver_type=self._active_newton_solver_type,
            )

        uid = cfg.uid
        source_path = _asset_file_path(cfg)
        if source_path is None:
            if cfg.urdf_cfg is None:
                logger.log_error(
                    "Robot configuration must have a valid source, fpath, or urdf_cfg."
                )
                return None

            cfg.fpath = cfg.urdf_cfg.assemble_urdf()
            source_path = cfg.fpath

            if isinstance(cfg.solver_cfg, dict) and not cfg.gripper_bindings:
                for solver in cfg.solver_cfg.values():
                    if hasattr(solver, "urdf_path") and solver.urdf_path is None:
                        solver.urdf_path = cfg.fpath

        if uid is None:
            uid = os.path.splitext(os.path.basename(source_path))[0]
            cfg.uid = uid
        if uid in self._robots:
            logger.log_error(f"Robot {uid} already exists.")
            return self._robots[uid]

        mounted_sensors = []
        if cfg.enable_sensor:
            sensor_uids = set(self._sensors)
            sensor_uids.update(getattr(self, "_pending_mounted_sensors", {}))
            for sensor_cfg in cfg.sensors:
                mounted_sensors.append(
                    _qualify_robot_mount(sensor_cfg, uid, sensor_uids)
                )

        was_materialized = self.spawn_result is not None
        robot = self._declare_spawn_articulation(cfg, Robot)
        self._robots[uid] = robot
        if was_materialized:
            self.prepare()
        for sensor_cfg in mounted_sensors:
            self.add_sensor(sensor_cfg)
        return robot

    def _declare_spawn_articulation(
        self,
        cfg: ArticulationCfg,
        facade_type: type[Articulation],
    ) -> Articulation:
        """Declare an articulation facade and bind its Batch after finalize.

        DexSim remains the sole articulation source loader. EmbodiChain applies
        regex/group configuration to the resolved descriptor before either
        backend materializes it. Runtime Batch data is created at the shared
        prepare boundary.
        """
        cfg = deepcopy(cfg)
        if cfg.urdf_attachments:
            from .spawn._urdf_attachments import _compose_urdf

            if cfg.source is not None or cfg.fpath is None:
                raise ValueError("URDF attachments require a file-backed URDF.")
            directory = TemporaryDirectory(prefix="embodichain-urdf-")
            cfg.fpath = _compose_urdf(
                cfg.fpath, cfg.urdf_attachments, Path(directory.name) / "robot.urdf"
            )
            if not hasattr(self, "_urdf_attachment_dirs"):
                self._urdf_attachment_dirs = []
            self._urdf_attachment_dirs.append(directory)
        if isinstance(cfg, RobotCfg) and cfg.gripper_bindings:
            from embodichain.lab.sim.utility.gripper_binding import (
                prepare_robot_grippers,
            )

            # Bound grippers validate the complete assembly's joint layout.
            prepare_robot_grippers(cfg)
        materials = {}
        constraints = []
        if _is_usd_path(_asset_file_path(cfg)):
            descriptor, materials, constraints = _load_usd_articulation(
                cfg,
                per_env=True,
                newton_solver_type=self._active_newton_solver_type,
            )
        else:
            descriptor = articulation_desc_from_cfg(
                cfg,
                per_env=True,
                newton_solver_type=self._active_newton_solver_type,
            )
        if cfg.uid is None:
            cfg.uid = descriptor.name

        cfg.root_props.fixed_base = bool(descriptor.fixed_base)
        cfg.root_props.self_collision_enabled = descriptor.enable_self_collision
        facade = facade_type(
            cfg=cfg,
            device=self.device,
        )
        if cfg.interpolate_joint_targets:
            from ._runtime_controls import _InterpolatedJointTargets

            facade._interpolated_targets = _InterpolatedJointTargets(self, cfg)

        self._validate_visual_config(cfg)
        self._spawn_scene.declare(
            "articulation",
            descriptor.name,
            descriptor,
            facade=facade,
            materials=materials,
            constraints=constraints,
            configure_source=partial(
                configure_articulation_desc,
                cfg=cfg,
                newton_solver_type=self._active_newton_solver_type,
            ),
        )
        self.notify_visualization_topology_changed()
        return facade

    def get_robot(self, uid: str) -> Robot | None:
        """Get a Robot by its unique ID.

        Args:
            uid (str): The unique ID of the robot.

        Returns:
            Robot | None: The robot instance if found, otherwise None.
        """
        if uid not in self._robots:
            logger.log_warning(f"Robot {uid} not found.")
            return None
        return self._robots[uid]

    def get_robot_uid_list(self) -> List[str]:
        """
        Retrieves a list of unique identifiers (UIDs) for all robots in the simulation system.

        Returns:
            list: A list containing the UIDs of the robots.
        """
        return list(self._robots.keys())

    def enable_entity_gizmo(
        self,
        config: EntityGizmoConfig | None = None,
    ) -> EntityGizmoManipulator:
        """Enable DexSim entity control and exclude the EmbodiChain ground.

        Called automatically on the first native window unless disabled in
        :class:`SimulationManagerCfg`. Explicit calls also work headlessly.
        DexSim retains this controller and its configuration across window
        close/reopen; reopening does not reapply the default configuration.

        Args:
            config: Native DexSim entity-Gizmo configuration.

        Returns:
            The active world-owned entity Gizmo manipulator.
        """
        controller = (
            self._world.enable_entity_gizmo()
            if config is None
            else self._world.enable_entity_gizmo(config)
        )
        self._auto_entity_gizmo_pending = False
        default_plane = getattr(self, "_default_plane", None)
        if default_plane is None:
            return controller
        result = controller.register_external_target(
            self._DEFAULT_PLANE_GIZMO_TARGET_ID,
            dexsim.interaction.EntityGizmoTargetType.RIGID_BODY,
            default_plane.native(),
            ActorType.STATIC,
        )
        if result != dexsim.interaction.EntityGizmoResult.SUCCESS:
            logger.log_warning(
                "Failed to exclude the default plane from entity Gizmo "
                f"control: {result}."
            )
        return controller

    def disable_entity_gizmo(self) -> None:
        """Disable native object interaction, including future window opens.

        Call :meth:`enable_entity_gizmo` to explicitly re-enable interaction.
        Robot IK controllers and Viser command permissions are independent.
        """
        self._world.disable_entity_gizmo()
        self._auto_entity_gizmo_pending = False

    def _enable_default_entity_gizmo(self) -> None:
        # Apply the startup default once; DexSim owns subsequent controller
        # state, including explicit native disable calls and window reopens.
        if self._window is not None and self._auto_entity_gizmo_pending:
            self.enable_entity_gizmo()

    def enable_gizmo(
        self,
        uid: str,
        control_part: str | None = None,
        gizmo_cfg: GizmoCfg | None = None,
    ) -> Gizmo | None:
        """Register Gizmo control for a simulation target.

        Robot controls support native windows and Viser; native IK activates
        on the configured toggle key. Explicit configuration takes precedence
        over automatically registered controls.

        Args:
            uid: UID of the robot, rigid object, or camera sensor.
            control_part: Robot control part used for IK/FK.
            gizmo_cfg: Gizmo appearance and robot IK configuration.

        Returns:
            The created Gizmo, or ``None`` if setup failed.
        """
        # Create gizmo key combining uid and control_part
        gizmo_key = f"{uid}:{control_part}" if control_part else uid

        if hasattr(self, "_disabled_robot_gizmos"):
            self._disabled_robot_gizmos.discard(gizmo_key)

        # Check if gizmo already exists
        if gizmo_key in self._gizmos:
            if gizmo_cfg is not None:
                self.disable_gizmo(uid, control_part)
                if hasattr(self, "_disabled_robot_gizmos"):
                    self._disabled_robot_gizmos.discard(gizmo_key)
            else:
                return self._gizmos[gizmo_key]

        # Search for target object in different collections
        target = None
        object_type = None

        if uid in self._robots:
            target = self._robots[uid]
            object_type = "robot"
        elif uid in self._rigid_objects:
            target = self._rigid_objects[uid]
            object_type = "rigid_object"
        elif uid in self._sensors:
            target = self._sensors[uid]
            object_type = "sensor"

        else:
            logger.log_error(
                f"Object with uid '{uid}' not found in any collection (robots, rigid_objects, sensors, articulations)."
            )
            return None

        gizmo: Gizmo | None = None
        try:
            gizmo = Gizmo(target, gizmo_cfg, control_part)
            self._gizmos[gizmo_key] = gizmo
            self.notify_visualization_topology_changed()
            logger.log_info(
                f"Gizmo registered for {object_type} '{uid}' with "
                f"control_part '{control_part}'."
            )

        except Exception as e:
            if gizmo is not None:
                gizmo.destroy()
            logger.log_error(
                f"Failed to create gizmo for {object_type} '{uid}' with control_part '{control_part}': {e}"
            )
            return None

        return gizmo

    def disable_gizmo(self, uid: str, control_part: str | None = None) -> None:
        """Disable a Gizmo and prevent its automatic recreation.

        Args:
            uid: Target asset UID.
            control_part: Robot control part. Omit to disable every part of a robot.
        """
        gizmo_key = f"{uid}:{control_part}" if control_part else uid
        if hasattr(self, "_disabled_robot_gizmos"):
            self._disabled_robot_gizmos.add(gizmo_key)
        robot = getattr(self, "_robots", {}).get(uid)
        if robot is not None and control_part is None:
            for key, gizmo in self.get_gizmo_items():
                if key != gizmo_key and gizmo.target is robot:
                    self.disable_gizmo(key)
        if gizmo_key not in self._gizmos:
            if robot is not None:
                return
            logger.log_warning(
                f"No gizmo found for '{uid}' with control_part '{control_part}'."
            )
            return

        try:
            gizmo = self._gizmos.pop(gizmo_key)
            if self._picker_gizmo == (uid, control_part):
                self._picker_gizmo = None
            try:
                if gizmo is not None:
                    gizmo.destroy()
            finally:
                self.notify_visualization_topology_changed()
            logger.log_info(
                f"Gizmo disabled for '{uid}' with control_part '{control_part}'"
            )
        except Exception as error:
            logger.log_error(
                f"Failed to disable gizmo for '{uid}' with control_part "
                f"'{control_part}': {error}"
            )

    def get_gizmo(
        self,
        uid: str,
        control_part: str | None = None,
    ) -> Gizmo | None:
        """Return an active Gizmo.

        Args:
            uid: Target asset UID.
            control_part: Robot control part, if applicable.

        Returns:
            Gizmo instance if found, otherwise ``None``.
        """
        gizmo_key = f"{uid}:{control_part}" if control_part else uid
        return self._gizmos.get(gizmo_key, None)

    def has_gizmo(self, uid: str, control_part: str | None = None) -> bool:
        """Check if a gizmo exists for the given UID and control part.

        Args:
            uid (str): Object UID to check
            control_part (str | None, optional): Control part name for robots. Defaults to None.

        Returns:
            bool: True if gizmo exists, False otherwise.
        """
        gizmo_key = f"{uid}:{control_part}" if control_part else uid
        return gizmo_key in self._gizmos

    def list_gizmos(self) -> dict[str, bool]:
        """List active Gizmo IDs and availability.

        Returns:
            Mapping from ``uid[:control_part]`` to availability.
        """
        return {
            gizmo_key: (gizmo is not None) for gizmo_key, gizmo in self._gizmos.items()
        }

    def get_gizmo_items(self) -> tuple[tuple[str, Gizmo], ...]:
        """Return a stable snapshot of active Gizmo IDs and controllers."""
        return tuple(
            (gizmo_key, gizmo)
            for gizmo_key, gizmo in getattr(self, "_gizmos", {}).items()
            if gizmo is not None
        )

    def process_visualization_commands(self) -> int:
        """Apply queued Viser Gizmo commands on the simulation thread.

        Returns:
            Number of commands accepted for active Gizmos.
        """
        runtime = self._visualization_runtime
        if runtime is None or not getattr(
            self.sim_config.visualization,
            "allow_commands",
            False,
        ):
            return 0
        accepted = 0
        for command in runtime.drain_gizmo_commands():
            if (
                command.run_id != runtime.exporter.run_id
                or command.scene_revision != runtime.exporter.scene_revision
            ):
                continue
            gizmo = self._gizmos.get(command.gizmo_id)
            if gizmo is None:
                continue
            source_id = f"viser:{command.client_id}"
            if command.phase in {"start", "update"} and not gizmo.begin_interaction(
                source_id
            ):
                continue
            position = torch.as_tensor(
                command.position,
                dtype=torch.float32,
                device=self.device,
            )
            position = position - self.arena_offsets[0]
            xyzw = quat_wxyz_to_xyzw(
                torch.as_tensor(
                    command.wxyz,
                    dtype=torch.float32,
                    device=self.device,
                )
            ).unsqueeze(0)
            pose = torch.eye(
                4,
                dtype=torch.float32,
                device=self.device,
            ).unsqueeze(0)
            pose[0, :3, :3] = matrix_from_quat(xyzw)[0]
            pose[0, :3, 3] = position
            if not gizmo.request_local_pose(pose, source_id=source_id):
                continue
            accepted += 1
            if command.phase == "end":
                gizmo.end_interaction(source_id)
        return accepted

    def _register_robot_gizmos(self) -> None:
        """Discover IK-capable parts without constructing another solver."""
        cfg = getattr(self.sim_config, "robot_ik_gizmo", None)
        if cfg is None or self.num_envs != 1:
            return
        native = self._window is not None
        viser = (
            self.sim_config.visualization.backend == "viser"
            and self.sim_config.visualization.allow_commands
        )
        if not native and not viser:
            return
        for uid, robot in self._robots.items():
            solver_cfgs = robot.cfg.solver_cfg
            if not isinstance(solver_cfgs, dict):
                continue
            for part, solver_cfg in solver_cfgs.items():
                key = f"{uid}:{part}"
                if (
                    uid in self._disabled_robot_gizmos
                    or key in self._disabled_robot_gizmos
                    or key in self._gizmos
                    or part not in (robot.control_parts or {})
                    or not getattr(solver_cfg, "root_link_name", None)
                    or not getattr(solver_cfg, "end_link_name", None)
                ):
                    continue
                if any(
                    gizmo.target is robot and gizmo.control_part == part
                    for _, gizmo in self.get_gizmo_items()
                ):
                    continue
                try:
                    self.enable_gizmo(uid, part, deepcopy(cfg))
                except Exception as error:
                    self._disabled_robot_gizmos.add(key)
                    logger.log_warning(
                        f"Could not register robot Gizmo '{key}': {error}"
                    )

    def update_gizmos(self) -> None:
        """Register robot controls, process interaction, and update active Gizmos."""
        self._register_robot_gizmos()
        self.process_pick_commands()
        self.process_visualization_commands()
        for gizmo_key, gizmo in list(
            getattr(self, "_gizmos", {}).items()
        ):  # Use list() to avoid modification during iteration
            if gizmo is not None:
                try:
                    if getattr(self, "_window", None) is not None:
                        gizmo.update_native(self._world)
                    gizmo.update()
                except Exception as error:
                    logger.log_warning(f"Error updating gizmo '{gizmo_key}': {error}")

    def process_pick_commands(self) -> int:
        """Apply queued Viser click-pick commands on the simulation thread.

        A non-empty pick attaches a picker-owned Gizmo to the clicked node;
        an empty pick (clicking empty space) clears it. Only one picker-owned
        Gizmo is kept at a time and user-created Gizmos are never touched.

        Returns:
            Number of pick commands drained from the visualization runtime.
        """
        runtime = self._visualization_runtime
        if runtime is None or not getattr(
            self.sim_config.visualization, "allow_commands", False
        ):
            return 0
        processed = 0
        for command in runtime.drain_pick_commands():
            processed += 1
            if (
                command.run_id != runtime.exporter.run_id
                or command.scene_revision != runtime.exporter.scene_revision
            ):
                continue
            if command.node_id is None:
                # Clicking empty space detaches the picker-owned Gizmo.
                self._release_picker_gizmo()
                continue
            resolved = runtime.exporter.resolve_node_target(command.node_id)
            if resolved is None:
                continue
            uid, kind = resolved
            if kind not in {"robot", "rigid"}:
                logger.log_warning(
                    f"Pick target kind {kind!r} (uid {uid!r}) is not gizmo-able; "
                    "only rigid objects and robots can be picked."
                )
                self._release_picker_gizmo()
                continue
            # Re-clicking the already-picked target is a no-op (avoids flicker
            # from recreating the same Gizmo, e.g. clicking near its handle).
            if self._picker_gizmo is not None and self._picker_gizmo[0] == uid:
                continue
            self._release_picker_gizmo()
            if any(key == uid or key.startswith(f"{uid}:") for key in self._gizmos):
                continue
            gizmo = self.enable_gizmo(uid=uid)
            if gizmo is not None:
                self._picker_gizmo = (uid, None)
        return processed

    def _release_picker_gizmo(self) -> None:
        """Detach the picker-owned Gizmo if one is currently attached."""
        if self._picker_gizmo is None:
            return
        uid, control_part = self._picker_gizmo
        self._picker_gizmo = None
        if self.has_gizmo(uid, control_part=control_part):
            self.disable_gizmo(uid, control_part=control_part)

    def toggle_gizmo_visibility(
        self, uid: str, control_part: str | None = None
    ) -> bool | None:
        """Toggle Gizmo visibility and return the new state, if it exists."""
        gizmo = self.get_gizmo(uid, control_part)
        if gizmo is not None:
            return gizmo.toggle_visibility()
        return None

    def set_gizmo_visibility(
        self, uid: str, visible: bool, control_part: str | None = None
    ) -> None:
        """Set Gizmo visibility by target UID and optional control part."""
        gizmo = self.get_gizmo(uid, control_part)
        if gizmo is not None:
            gizmo.set_visible(visible)

    def add_sensor(self, sensor_cfg: SensorCfg) -> BaseSensor:
        """Create a sensor on the pre-created simulation Arenas.

        Cameras use Scene-owned native batches and shared CameraGroups. A camera
        attached to an articulation link is created immediately and attached
        after the physical Spawn scene is prepared. Contact sensors are created
        after preparation and query contacts through the backend-neutral Spawn
        Scene API.

        Args:
            sensor_cfg (SensorCfg): configuration for the sensor.

        Returns:
            BaseSensor: The added sensor instance handle.
        """
        sensor_type = sensor_cfg.sensor_type
        uid = sensor_cfg.uid
        if uid is None:
            index = len(self._sensors)
            uid = f"{sensor_type.lower()}_{index}"
            while uid in self._sensors or uid in getattr(
                self, "_pending_mounted_sensors", {}
            ):
                index += 1
                uid = f"{sensor_type.lower()}_{index}"
            sensor_cfg.uid = uid
        if uid in self._sensors or uid in getattr(self, "_pending_mounted_sensors", {}):
            raise ValueError(f"Sensor {uid!r} already exists.")

        registration, sensor_factory, legacy_factory = _resolve_sensor_factory(
            sensor_type, self.SUPPORTED_SENSOR_TYPES
        )
        has_gaussians = (
            getattr(getattr(self, "_spawn_scene", None), "has_gaussians", False) is True
        )
        if has_gaussians:
            self._validate_gaussian_camera(sensor_cfg, sensor_factory)
        if (
            legacy_factory
            and sensor_type == "ContactSensor"
            and not self.physics.supports_contact_sensor
        ):
            raise NotImplementedError(
                f"ContactSensor is not supported by the {self.physics.name} "
                "physics backend."
            )
        if legacy_factory and (
            getattr(sensor_cfg, "mount", None) is not None
            or getattr(sensor_cfg, "sample_phase", None) is not None
        ):
            raise TypeError(
                "Physical mounts and scheduled sampling require a context-backed sensor registration."
            )
        if not legacy_factory:
            if not isinstance(sensor_cfg, registration.config_cls):
                raise TypeError(
                    f"Sensor {sensor_type!r} requires {registration.config_cls.__name__}."
                )
            sensor_cfg.validate()
            if sensor_cfg.sample_phase == "render":
                self._require_native_renderer("Render-sampled sensors")
            self.prepare()
            if (
                isinstance(sensor_cfg, CameraCfg)
                and sensor_cfg.extrinsics.parent is not None
            ):
                # Validate before allocating native resources in a context factory.
                self._resolve_spawn_sensor_parent_nodes(sensor_cfg.extrinsics.parent)
            sensor = sensor_factory(
                sensor_cfg, context=SensorContext.from_manager(self)
            )
            if not isinstance(sensor, BaseSensor):
                raise TypeError(
                    f"Sensor factory {sensor_type!r} must return BaseSensor."
                )
        elif isinstance(sensor_factory, type) and issubclass(sensor_factory, Camera):
            if len(self._arenas) != self.num_envs:
                raise RuntimeError(
                    "Camera creation requires all Spawn Arenas to be "
                    f"prepared ({len(self._arenas)} of {self.num_envs} ready)."
                )
            parent_nodes = None
            result = self.spawn_result
            if (
                sensor_cfg.extrinsics.parent is not None
                and result is not None
                and self._ready_spawn_topology_revision == int(result.topology_revision)
                and not result.needs_rebuild
                and not self._spawn_scene.builder.has_pending_changes
            ):
                # Resolve before allocating native camera views so an invalid
                # parent cannot leave partially constructed render resources.
                # Pre-created Arenas alone do not make Newton assets ready.
                parent_nodes = self._resolve_spawn_sensor_parent_nodes(
                    sensor_cfg.extrinsics.parent
                )
            sensor = sensor_factory(
                sensor_cfg,
                self.device,
                owner=self,
            )
            if parent_nodes is not None:
                sensor.attach_to_parent_nodes(parent_nodes)
            elif sensor_cfg.extrinsics.parent is not None:
                # Also retry at the same topology revision after a failed bind.
                self._camera_attachment_topology_revision = -1
        elif isinstance(sensor_factory, type) and issubclass(
            sensor_factory, ContactSensor
        ):
            self.prepare()
            # DexUni resolves its contact path while preparing the Spawn scene,
            # so the early capability check above is not sufficient.
            if not self.physics.supports_contact_sensor:
                raise NotImplementedError(
                    f"ContactSensor is not supported by the {self.physics.name} "
                    "physics backend with the resolved solver/device."
                )
            sensor = sensor_factory(
                sensor_cfg,
                self.device,
                owner=self,
            )
        else:
            # Custom native sensors require a prepared physics scene; cameras
            # only depend on the pre-created Arenas.
            self.prepare()
            if (
                isinstance(sensor_cfg, CameraCfg)
                and sensor_cfg.extrinsics.parent is not None
            ):
                self._resolve_spawn_sensor_parent_nodes(sensor_cfg.extrinsics.parent)
            # Preserve custom test/plugin factories whose two-argument
            # constructor predates the manager-owned render context.
            sensor = sensor_factory(sensor_cfg, self.device)
            if isinstance(sensor_cfg, CameraCfg) and isinstance(sensor, Camera):
                try:
                    self._attach_camera_parent(sensor)
                except Exception:
                    sensor.destroy()
                    raise

        if has_gaussians and isinstance(sensor, Camera):
            try:
                self._validate_gaussian_camera(sensor.cfg, type(sensor))
            except Exception:
                sensor.destroy()
                raise
        if not legacy_factory:
            try:
                result = self.spawn_result
                revision = int(result.topology_revision) if result is not None else 0
                self._bind_sensor(sensor, revision)
                if isinstance(sensor, Camera):
                    self._attach_camera_parent(sensor)
            except BaseException:
                self._release_sensor(sensor)
                raise
            self.__dict__.setdefault("_managed_sensors", {})[uid] = sensor
            if sensor.cfg.sample_phase is not None:
                self.__dict__.setdefault("_sampling_sensors", {}).setdefault(
                    sensor.cfg.sample_phase, {}
                )[uid] = sensor
        self._sensors[uid] = sensor
        self.notify_visualization_topology_changed()
        return sensor

    def _bind_sensor(self, sensor: BaseSensor, topology: int) -> None:
        offset = sensor.cfg.mount
        mount_pose = None
        parent_uid = None
        if offset is not None:
            transform = offset.transformation.to(device=self.device)
            if offset.parent is None:
                mount_pose = lambda: transform.expand(self.num_envs, -1, -1).clone()
            elif offset.parent in self._rigid_objects:
                parent_uid = offset.parent
                asset = self._rigid_objects[parent_uid]
                if asset.num_instances not in (1, self.num_envs):
                    raise RuntimeError(
                        f"Invalid instance count for sensor parent {offset.parent!r}."
                    )
                mount_pose = (
                    lambda: asset.get_local_pose(to_matrix=True).expand(
                        self.num_envs, -1, -1
                    )
                    @ transform
                )
            else:
                parent_uid, asset, link = _resolve_link(
                    offset.parent,
                    {**self._articulations, **self._robots},
                    self.num_envs,
                )
                mount_pose = (
                    lambda: asset.get_link_pose(link, to_matrix=True) @ transform
                )
        sensor._bind(topology, mount_pose)
        sensor._mount_parent_uid = parent_uid

    @staticmethod
    def _release_sensor(sensor: BaseSensor) -> None:
        try:
            if isinstance(sensor, BaseSensor):
                sensor._unbind()
        finally:
            destroy = getattr(sensor, "destroy", None)
            if callable(destroy):
                destroy()

    def _attach_camera_parent(self, sensor: Camera) -> None:
        """Resolve and attach one camera to its configured parent nodes."""
        parent = sensor.cfg.extrinsics.parent
        if parent is None:
            return
        parent_nodes = self._resolve_spawn_sensor_parent_nodes(parent)
        sensor.attach_to_parent_nodes(parent_nodes)

    def _attach_parented_cameras(self) -> None:
        """Attach pending cameras without resetting already attached views."""
        for sensor in self._sensors.values():
            if isinstance(sensor, Camera) and sensor.cfg.extrinsics.parent is not None:
                if sensor.is_attached:
                    # Eager Default additions can change link-name ambiguity
                    # without replacing this camera's existing parent nodes.
                    self._resolve_spawn_sensor_parent_nodes(
                        sensor.cfg.extrinsics.parent
                    )
                else:
                    self._attach_camera_parent(sensor)

    def _resolve_spawn_sensor_parent_nodes(self, parent: str) -> list[object]:
        """Resolve one canonical articulation link to a render node per Arena.

        A plain link name remains compatible with existing CameraCfg values.
        When more than one robot/articulation owns that link, callers can use
        ``"<asset_uid>/<link_name>"`` to disambiguate without introducing
        backend clone suffixes.
        """
        assets: dict[str, Articulation] = {
            **self._articulations,
            **self._robots,
        }
        return resolve_parent_nodes(parent, assets, self.num_envs)

    def get_sensor(self, uid: str) -> BaseSensor | None:
        """Get a sensor by its UID.

        Args:
            uid (str): The UID of the sensor.

        Returns:
            BaseSensor | None: The sensor instance if found, otherwise None.
        """
        if uid not in self._sensors:
            logger.log_warning(f"Sensor {uid} not found.")
            return None
        return self._sensors[uid]

    def get_sensor_uid_list(self) -> List[str]:
        """Get current sensor uid list

        Returns:
            List[str]: list of sensor uid.
        """
        return list(self._sensors.keys())

    def remove_asset(self, uid: str) -> bool:
        """Remove an asset by its UID.

        Scene-owned lights, sensors and physical assets are supported. Removing a robot also
        destroys its automatically initialized mounted cameras.

        Args:
            uid (str): The UID of the asset.
        Returns:
            bool: True if the asset is removed successfully, otherwise False.
        """
        pending = getattr(self, "_pending_mounted_sensors", {})
        if uid in pending:
            del pending[uid]
            return True
        if uid in self._sensors:
            sensor = self._sensors.pop(uid)
            getattr(self, "_managed_sensors", {}).pop(uid, None)
            for sensors in getattr(self, "_sampling_sensors", {}).values():
                sensors.pop(uid, None)
            self._release_sensor(sensor)
            self.notify_visualization_topology_changed()
            return True

        if uid in self._lights:
            self._lights[uid].destroy()
            del self._lights[uid]
            self.notify_visualization_topology_changed()
            return True

        scene = self._spawn_scene
        if uid not in scene:
            return False
        if uid == "default_plane" and self.sim_config.enable_ground_plane:
            raise ValueError("The Spawn-owned default plane cannot be removed.")

        scene._require_removable(uid)
        robot = self._robots.get(uid)
        if robot is not None and robot.cfg.enable_sensor:
            for sensor_cfg in robot.cfg.sensors:
                queued = pending.get(sensor_cfg.uid)
                if queued is not None:
                    offset = (
                        queued.extrinsics
                        if isinstance(queued, CameraCfg)
                        else queued.mount
                    )
                    if offset is not None and (offset.parent or "").startswith(
                        f"{uid}/"
                    ):
                        pending.pop(sensor_cfg.uid)
                sensor = self._sensors.get(sensor_cfg.uid)
                if (
                    sensor is not None
                    and (
                        sensor.cfg.extrinsics
                        if isinstance(sensor, Camera)
                        else sensor.cfg.mount
                    )
                    is not None
                    and (
                        (
                            sensor.cfg.extrinsics
                            if isinstance(sensor, Camera)
                            else sensor.cfg.mount
                        ).parent
                        or ""
                    ).startswith(f"{uid}/")
                ):
                    self.remove_asset(sensor_cfg.uid)

        for sensor_uid, sensor in tuple(getattr(self, "_managed_sensors", {}).items()):
            if sensor._mount_parent_uid == uid:
                self.remove_asset(sensor_uid)

        for group in tuple(getattr(self, "_marker_groups", {}).values()):
            group._detach_parent(uid)
        was_materialized = scene.builder.is_finalized
        self._forget_rigid_constraints(uid)
        scene.remove(uid)
        visual = getattr(self, "_visual_objects", {}).get(uid)
        if visual is not None:
            visual._release_spawn_references()
        if was_materialized:
            self.prepare()

        if robot is not None:
            for key, gizmo in self.get_gizmo_items():
                if gizmo.target is robot:
                    self.disable_gizmo(key)
            self._disabled_robot_gizmos = {
                key
                for key in self._disabled_robot_gizmos
                if key != uid and not key.startswith(f"{uid}:")
            }

        getattr(self, "_visual_objects", {}).pop(uid, None)
        self._rigid_objects.pop(uid, None)
        self._rigid_object_groups.pop(uid, None)
        self._deformable_objects.pop(uid, None)
        getattr(self, "_cable_objects", {}).pop(uid, None)
        self._articulations.pop(uid, None)
        self._robots.pop(uid, None)
        self.notify_visualization_topology_changed()
        return True

    def add_marker_group(self, cfg: MarkerGroupCfg) -> MarkerGroup:
        """Create an empty render-only marker group with a stable unique name.

        Args:
            cfg: Prototypes and environment/world coordinate scope. Environment
                groups use all ``num_envs`` environments by default. Use
                ``group.update(...)`` to populate instances. Viser groups do
                not allocate native geometry. Native groups require DexSim's
                ``RenderBody`` and ``MaterialInst`` overlay properties.

        Returns:
            Mutable marker group owned by this simulation manager.

        Raises:
            ValueError: If the name is in use or configuration is invalid.
            RuntimeError: If the native engine lacks debug overlay support.
        """
        if cfg.name in self._marker_groups or cfg.name in self._markers:
            raise ValueError(f"Marker {cfg.name!r} already exists.")
        cfg.validate()
        group = MarkerGroup(
            cfg,
            num_envs=self.num_envs,
            origins=self.arena_offsets if cfg.scope == "env" else None,
            pose_resolver=self._resolve_marker_parent_poses,
            on_change=self._publish_marker_group,
            on_remove=self._remove_marker_group,
        )
        if (
            self.sim_config.visualization.backend != "viser"
            and self._native_markers is None
            and self.has_native_renderer
        ):
            self._native_markers = NativeMarkerRenderer(
                self._spawn_scene.builder.result,
                # The 0.6.0rc1 OptiX offscreen compositor drops raster overlays.
                use_scene_for_overlays=self.sim_config.render_cfg.renderer
                in {"fast-rt", "rt"},
            )
        self._marker_groups[group.name] = group
        return group

    def _resolve_marker_parent_poses(
        self, parent: str, link_name: str | None, env_ids: list[int]
    ) -> object:
        """Read live domain poses without retaining native nodes or preparing Spawn."""
        asset = None
        articulated = False
        for registry_name in ("_rigid_objects", "_robots", "_articulations"):
            registry = getattr(self, registry_name, {})
            if parent in registry:
                asset = registry[parent]
                articulated = registry_name != "_rigid_objects"
                break
        if asset is None:
            raise KeyError(
                f"Marker parent {parent!r} is not a registered rigid object, robot or articulation."
            )
        if self.spawn_result is None or not asset.is_spawn_bound:
            raise RuntimeError(
                f"Marker parent {parent!r} requires a prepared and bound scene; call prepare() explicitly."
            )
        if link_name is not None:
            if not articulated:
                raise ValueError("link_name requires a robot or articulation parent.")
            if link_name not in asset.link_names:
                raise ValueError(f"Marker parent {parent!r} has no link {link_name!r}.")
            return asset.get_link_pose(link_name, env_ids=env_ids)
        return asset.get_local_pose()[env_ids]

    def _refresh_marker_attachments(self) -> None:
        """Refresh native overlays; browser capture keeps the host's cadence."""
        for group in tuple(getattr(self, "_marker_groups", {}).values()):
            try:
                group._refresh_attachments(on_change=self._publish_native_marker_group)
            except Exception as error:
                # Automatic visual refresh must not interrupt physics/accounting.
                # Group publication rolls back, allowing a later host sync to retry.
                logger.log_warning(
                    f"Marker attachment refresh failed for {group.name!r}: {error!r}"
                )

    def get_marker_group(self, name: str) -> MarkerGroup:
        """Return a registered marker group.

        Args:
            name: Stable group name.

        Returns:
            The existing group; unknown names raise ``KeyError``.
        """
        return self._marker_groups[name]

    def get_marker_overlays(self) -> tuple[MeshMarkerOverlay, ...]:
        """Capture detached group geometry and world poses for visualization.

        Returns:
            Complete marker mesh snapshots without stepping physics.
        """
        return tuple(
            mesh
            for group in getattr(self, "_marker_groups", {}).values()
            for mesh in group.snapshot()
        )

    def _publish_native_marker_group(self, group: MarkerGroup) -> None:
        if self._native_markers is not None:
            self._native_markers.publish(group.name, group.snapshot())

    def _publish_marker_group(self, group: MarkerGroup) -> None:
        self._publish_native_marker_group(group)
        self._capture_marker_groups(raise_errors=True)

    def _remove_marker_group(self, group: MarkerGroup) -> None:
        if self._native_markers is not None:
            self._native_markers.remove(group.name)
        self._marker_groups.pop(group.name, None)
        self._capture_marker_groups()

    def _capture_marker_groups(self, *, raise_errors: bool = False) -> None:
        # Marker publication must not prepare pending declarations or synchronize
        # an unprepared physics scene. Use only the already-published manifest;
        # a dirty topology is refreshed by the next explicit host capture/update.
        # Unpublished substeps belong to render_frame(), after every observer
        # and attachment refresh; a marker edit must not force an early frame.
        runtime = self._visualization_runtime
        if (
            runtime is None
            or getattr(self, "_pending_record_dt", 0.0) > 0
            or self._visualization_error_reported
            or self._visualization_manifest_topology_revision
            != self._visualization_topology_revision
        ):
            return
        try:
            runtime.capture(
                sim_step=self._visualization_sim_step,
                sim_time=self._visualization_sim_time,
                overlays=self._visualization_overlays,
                force=True,
                capture_camera_images=False,
            )
        except Exception as error:
            logger.log_warning(f"Viser marker update failed: {error!r}")
            self._visualization_error_reported = True
            if raise_errors:
                raise

    def clear_markers(self) -> None:
        """Remove all new marker groups and legacy axes from this simulation."""
        for group in tuple(getattr(self, "_marker_groups", {}).values()):
            group.remove()
        for name in tuple(self._markers):
            self.remove_marker(name)

    def draw_marker(
        self,
        cfg: MarkerCfg,
    ) -> MeshObject:
        """Draw visual markers in the simulation scene for debugging and visualization.

        Drawing markers does not advance physics. Call
        :meth:`capture_visualization` to publish them to Viser without stepping.

        Args:
            cfg (MarkerCfg): Marker configuration with the following key parameters:

                - name (str): Unique identifier for the marker group
                - marker_type (str): Type of marker ("axis" currently supported)
                - axis_xpos (np.ndarray | List[np.ndarray]): 4x4 transformation matrices
                  for marker positions and orientations
                - axis_size (float): Thickness of axis arrows
                - axis_len (float): Length of axis arrows
                - arena_index (int): Arena index for placement (-1 for global)

        Returns:
            List[MeshObject]: List of created marker handles, False if invalid input,
            None if no poses provided.

        .. code-block:: python

            cfg = MarkerCfg(name="test_axis", marker_type="axis", axis_xpos=np.eye(4))
            markers = sim.draw_marker(cfg)
        """
        # Validate marker type
        if cfg.marker_type != "axis":
            logger.log_error(
                f"Unsupported marker type '{cfg.marker_type}'. Currently only 'axis' is supported."
            )
            return False

        draw_xpos = deepcopy(cfg.axis_xpos)
        if isinstance(draw_xpos, torch.Tensor):
            draw_xpos = draw_xpos.detach().cpu().numpy()
        elif isinstance(draw_xpos, (list, tuple)):
            draw_xpos = [
                item.detach().cpu().numpy() if isinstance(item, torch.Tensor) else item
                for item in draw_xpos
            ]
        draw_xpos = np.array(draw_xpos)
        if draw_xpos.ndim == 2:
            if draw_xpos.shape == (4, 4):
                draw_xpos = np.expand_dims(draw_xpos, axis=0)
            else:
                logger.log_error(
                    f"axis_xpos must be of shape (N, 4, 4), got {draw_xpos.shape}."
                )
                return False
        elif draw_xpos.ndim != 3 or draw_xpos.shape[1:] != (4, 4):
            logger.log_error(
                f"axis_xpos must be of shape (N, 4, 4), got {draw_xpos.shape}."
            )
            return False

        original_name = (
            f"{cfg.name}_{cfg.arena_index}" if cfg.arena_index >= 0 else cfg.name
        )
        name = original_name
        count = 0

        while name in self._markers or name in getattr(self, "_marker_groups", {}):
            count += 1
            name = f"{original_name}_{count}"
        if count > 0:
            logger.log_warning(
                f"Marker name '{original_name}' already exists. Using '{name}'."
            )

        marker_num = len(draw_xpos)
        if marker_num == 0:
            logger.log_warning(f"No marker poses provided.")
            return None

        env = self.get_env(cfg.arena_index)

        # Create markers based on marker type
        marker_handles = []

        if cfg.marker_type == "axis":
            # Create coordinate axes
            axis_option = dexsim.types.AxisOption(
                lx=cfg.axis_len,
                ly=cfg.axis_len,
                lz=cfg.axis_len,
                size=cfg.axis_size,
                arrow_type=cfg.arrow_type,
                corner_type=cfg.corner_type,
                tag_type=dexsim.types.AxisTagType.NONE,
            )

            for i, pose in enumerate(draw_xpos):
                axis_handle = env.create_axis(axis_option)
                axis_handle.set_local_pose(pose)
                marker_handles.append(axis_handle)

        # TODO: Add support for other marker types in the future
        # elif cfg.marker_type == "line":
        #     # Create line markers
        #     pass
        # elif cfg.marker_type == "point":
        #     # Create point markers
        #     pass

        self._markers[name] = _AxisMarkerGroup(
            handles=tuple(marker_handles),
            arena_index=cfg.arena_index,
            axis_length=cfg.axis_len,
            axis_radius=cfg.axis_size,
        )

        return marker_handles

    def remove_marker(self, name: str) -> bool:
        """Remove markers (including axis) with the given name.

        Args:
            name (str): The name of the marker to remove.
        Returns:
            bool: True if the marker was removed successfully, False otherwise.
        """
        if name in getattr(self, "_marker_groups", {}):
            self._marker_groups[name].remove()
            return True
        if name not in self._markers:
            logger.log_warning(f"Marker {name} not found.")
            return False
        try:
            marker_group = self._markers[name]
            env = self.get_env(marker_group.arena_index)
            for marker_handle in marker_group.handles:
                if marker_handle is not None:
                    env.remove_actor(marker_handle.get_name())
            self._markers.pop(name)
            return True
        except Exception as e:
            logger.log_warning(f"Failed to remove marker {name}: {str(e)}")
            return False

    def get_axis_marker_items(
        self,
    ) -> tuple[tuple[str, tuple[MeshObject, ...], float, float], ...]:
        """Return active axes for backend-neutral visualization.

        Returns:
            Tuples containing the marker name, native handles, axis length, and
            axis radius for each active marker group.
        """
        return tuple(
            (
                name,
                group.handles,
                group.axis_length,
                group.axis_radius,
            )
            for name, group in self._markers.items()
        )

    def add_custom_window_control(self, controls: list[ObjectManipulator]) -> None:
        """Add one or more custom window input controls.

        This method registers additional :class:`ObjectManipulator` instances
        with the simulation window so they can handle input events alongside
        any default controls.

        Args:
            controls (list[ObjectManipulator]): A list of initialized
                ObjectManipulator instances to add to the current window.
                Each control will be registered via ``window.add_input_control``.
                If no window is available, the controls are not added and a
                warning is logged.
        """
        if self.viewer is None:
            logger.log_warning("No window available to add custom controls.")
            return

        for control in controls:
            self.viewer.add_input_control(control)

    def _register_default_window_controls(self) -> None:
        """Register configured built-in controls on an available window."""
        if getattr(self, "_window", None) is None:
            return
        if (
            getattr(self, "_window_record_hotkey_cfg", None) is not None
            and getattr(self, "_window_record_input_control", None) is None
        ):
            self.enable_window_record_hotkey(**self._window_record_hotkey_cfg)
        if (
            getattr(self, "_window_capture_hotkey_cfg", None) is not None
            and getattr(self, "_window_capture_input_control", None) is None
        ):
            self.enable_window_capture_hotkey(**self._window_capture_hotkey_cfg)
        if (
            getattr(self, "_window_camera_pose_hotkey_cfg", None) is not None
            and getattr(self, "_window_camera_pose_input_control", None) is None
        ):
            self.enable_window_camera_pose_hotkey(**self._window_camera_pose_hotkey_cfg)

    @staticmethod
    def _resolve_window_hotkey_code(hotkey: object) -> int:
        """Resolve an ``InputKey``, scancode, or single-letter hotkey."""
        if isinstance(hotkey, str):
            normalized = hotkey.strip().upper()
            if len(normalized) == 1:
                normalized = f"SCANCODE_{normalized}"
            elif not normalized.startswith("SCANCODE_"):
                normalized = f"SCANCODE_{normalized}"
            try:
                from dexsim.types import InputKey

                hotkey = getattr(InputKey, normalized)
            except (AttributeError, TypeError) as exc:
                raise ValueError(
                    f"Unknown native-window hotkey {hotkey!r}. Use an InputKey, "
                    "SDL scancode, or a single letter."
                ) from exc

        value = getattr(hotkey, "value", hotkey)
        if isinstance(value, Integral):
            return int(value)
        raise TypeError(
            "Native-window hotkey must be an InputKey, integer scancode, or string."
        )

    @classmethod
    def _validate_window_capture_hotkey(cls, hotkey: object) -> int:
        """Validate a capture key against native and EmbodiChain controls."""
        key_code = cls._resolve_window_hotkey_code(hotkey)
        from dexsim.types import InputKey

        reserved_names = (
            # Existing EmbodiChain controls.
            "SCANCODE_R",
            "SCANCODE_P",
            "SCANCODE_I",
            # DexSim selection and entity-gizmo controls.
            "SCANCODE_F",
            "SCANCODE_L",
            "SCANCODE_G",
            # DexSim camera movement controls.
            "SCANCODE_W",
            "SCANCODE_A",
            "SCANCODE_S",
            "SCANCODE_D",
            "SCANCODE_E",
            "SCANCODE_Q",
            "SCANCODE_SPACE",
        )
        reserved_codes = {int(getattr(InputKey, name).value) for name in reserved_names}
        if key_code in reserved_codes:
            raise ValueError(
                "Window capture hotkey conflicts with an existing native-window "
                "control. Choose an unused key such as 'c'."
            )
        return key_code

    @staticmethod
    def _build_window_capture_output(
        save_path: str | os.PathLike[str] | None,
        image_prefix: str,
    ) -> Path:
        """Resolve a PNG path for a native viewer capture."""
        if save_path is None:
            output_dir = Path.cwd() / "outputs" / "images"
            timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S-%f")
            return output_dir / f"{image_prefix}_{timestamp}.png"

        path = Path(save_path)
        if path.suffix.lower() != ".png":
            path = (
                path.with_suffix(".png")
                if path.suffix
                else path.with_name(path.name + ".png")
            )
        return path

    @staticmethod
    def _normalize_window_capture_image(image: object) -> np.ndarray | None:
        """Copy and validate one renderer image for ownership-safe use."""
        if image is None:
            return None
        try:
            array = np.asarray(image)
        except Exception:
            return None
        if array.size == 0 or array.ndim not in (2, 3):
            return None
        if array.ndim == 3 and array.shape[2] not in (1, 3, 4):
            return None

        if array.dtype != np.uint8:
            if np.issubdtype(array.dtype, np.floating):
                finite = np.nan_to_num(array, nan=0.0, posinf=1.0, neginf=0.0)
                if finite.size and float(np.max(finite)) <= 1.0:
                    finite = finite * 255.0
                array = finite
            array = np.clip(array, 0, 255).astype(np.uint8)
        return np.array(array, dtype=np.uint8, order="C", copy=True)

    @staticmethod
    def _write_window_capture_png(image: np.ndarray, path: Path) -> None:
        """Write an RGB/RGBA/gray uint8 image as a PNG without optional deps."""
        array = np.asarray(image, dtype=np.uint8)
        if array.ndim == 2:
            color_type = 0
        elif array.ndim == 3 and array.shape[2] == 1:
            array = array[..., 0]
            color_type = 0
        elif array.ndim == 3 and array.shape[2] == 3:
            color_type = 2
        elif array.ndim == 3 and array.shape[2] == 4:
            color_type = 6
        else:
            raise ValueError(f"Unsupported PNG image shape {array.shape}.")

        height, width = array.shape[:2]
        rows = b"".join(b"\x00" + row.tobytes() for row in array)

        def chunk(kind: bytes, payload: bytes) -> bytes:
            return (
                struct.pack(">I", len(payload))
                + kind
                + payload
                + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
            )

        png = b"\x89PNG\r\n\x1a\n"
        png += chunk(
            b"IHDR",
            struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0),
        )
        png += chunk(b"IDAT", zlib.compress(rows))
        png += chunk(b"IEND", b"")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(png)

    def _capture_native_window_frame(self) -> np.ndarray | None:
        """Read one owned frame from DexSim's native window when available."""
        if self._window is None:
            return None
        get_picture = getattr(self._window, "get_picture", None)
        if not callable(get_picture):
            return None
        frame = self._normalize_window_capture_image(get_picture())
        if frame is None:
            logger.log_warning(
                "Native window did not provide a non-empty rendered frame."
            )
        return frame

    def _capture_window_fallback_frame(self) -> np.ndarray | None:
        """Capture the current window pose through an offscreen camera fallback.

        When a native window surface lacks CPU readback, the fallback uses
        the current viewer pose and reads one frame from an offscreen camera.
        """
        if self._window is None:
            return None
        get_pose_matrix = getattr(self._window, "get_pose_matrix", None)
        if not callable(get_pose_matrix):
            return None

        try:
            pose = np.asarray(get_pose_matrix(), dtype=np.float32)
            if pose.shape != (4, 4):
                raise ValueError(f"expected a 4x4 pose, got {pose.shape}")
            capture_camera = getattr(self, "_window_capture_camera", None)
            if capture_camera is None:
                camera_name = f"viewer_capture_camera_{self.instance_id}"
                capture_camera = self._env.create_camera(
                    camera_name, self.sim_config.width, self.sim_config.height
                )
                self._window_capture_camera = capture_camera
            camera = capture_camera
            if hasattr(camera, "is_open") and camera.is_open() is False:
                camera.open_camera()
            camera.set_world_pose(pose)
            camera.render()
            return self._normalize_window_capture_image(camera.get_rgb_map())
        except Exception as exc:
            logger.log_warning(
                "Native window capture fallback could not render the current "
                f"viewport: {exc}"
            )
            return None

    def capture_window(
        self,
        save_path: str | os.PathLike[str] | None = None,
        image_prefix: str = "viewer_capture",
    ) -> np.ndarray | None:
        """Capture one owned image from the current native viewer viewport.

        The method first consumes DexSim's native ``Windows.get_picture()``
        frame. If the method is missing or returns an empty frame, an offscreen
        camera is rendered at the current viewer pose. A native readback error
        returns ``None`` without querying the possibly retired window camera. The
        fallback supports Hybrid and Fast-RT window implementations whose
        swapchain does not expose a CPU buffer.

        Args:
            save_path: Optional PNG path.  A ``.png`` suffix is added when it
                is omitted.  When ``None``, the image is returned without
                writing a file.
            image_prefix: Prefix used by the native hotkey when it generates a
                default output path.  Direct calls that omit ``save_path`` only
                return the image and do not write a file.

        Returns:
            A caller-owned ``uint8`` image array, or ``None`` when the window is
            closed or neither readback path produced a non-empty frame.
        """
        if self._window is None or getattr(self, "is_window_opened", True) is False:
            logger.log_warning("No simulation window available to capture.")
            return None

        try:
            frame = self._capture_native_window_frame()
        except Exception as exc:
            logger.log_warning(f"Native window frame readback failed: {exc}")
            return None
        if frame is None:
            frame = self._capture_window_fallback_frame()
        if frame is None:
            logger.log_warning(
                "Native window capture produced no image; no file was written."
            )
            return None

        if save_path is not None:
            path = self._build_window_capture_output(save_path, image_prefix)
            try:
                self._write_window_capture_png(frame, path)
            except Exception as exc:
                logger.log_warning(f"Failed to save native window capture: {exc}")
            else:
                logger.log_info(f"Native window capture saved to {path}")
        return frame

    def capture_window_image(
        self,
        save_path: str | os.PathLike[str] | None = None,
    ) -> np.ndarray | None:
        """Alias for :meth:`capture_window` for image-oriented callers.

        Args:
            save_path: Optional PNG path to write alongside the returned image.

        Returns:
            The owned image array, or ``None`` when capture is unavailable.
        """
        return self.capture_window(save_path=save_path)

    def enable_window_capture_hotkey(
        self,
        save_path: str | os.PathLike[str] | None = None,
        image_prefix: str = "viewer_capture",
        hotkey: object = "c",
    ) -> bool:
        """Register a hotkey that requests one native viewer frame as a PNG.

        The input callback queues the request. The next :meth:`render_frame`
        (also entered by :meth:`update`) captures it on the caller's thread,
        since native window readback cannot block the render thread. Closing
        the window discards its pending requests.

        Args:
            save_path: Optional PNG path.  If omitted, a timestamped path is
                generated under ``outputs/images`` for each key press.
            image_prefix: Prefix for generated output names.
            hotkey: DexSim ``InputKey``, SDL scancode, or key name to register.

        Returns:
            Whether the control is registered on an open native window.

        Raises:
            ValueError: If the key conflicts with an existing native control.
        """
        self._validate_window_capture_hotkey(hotkey)
        self._window_capture_hotkey_cfg = {
            "save_path": save_path,
            "image_prefix": image_prefix,
            "hotkey": hotkey,
        }
        if self._window is None:
            logger.log_warning(
                "No simulation window available yet. The viewer capture hotkey "
                "will be registered after `open_window()`."
            )
            return False
        if getattr(self, "_window_capture_input_control", None) is not None:
            return True

        sim = self

        class WindowCaptureEvent(ObjectManipulator):
            def on_key_down(self, key: int) -> None:
                config = sim._window_capture_hotkey_cfg
                if key == sim._resolve_window_hotkey_code(config["hotkey"]):
                    output_path = sim._build_window_capture_output(
                        config["save_path"], config["image_prefix"]
                    )
                    sim._window_capture_requests.put((self, output_path))

        self._window_capture_input_control = WindowCaptureEvent()
        self._window.add_input_control(self._window_capture_input_control)
        logger.log_info(
            f"Viewer capture hotkey registered. Press {hotkey!r} to save a frame."
        )
        return True

    def _process_window_capture_requests(self) -> None:
        """Consume native-input requests outside the render-owner callback."""
        requests = getattr(self, "_window_capture_requests", None)
        if requests is None:
            return
        while True:
            try:
                control, output_path = requests.get_nowait()
            except queue.Empty:
                return
            if control is getattr(self, "_window_capture_input_control", None):
                self.capture_window(save_path=output_path)

    def _build_window_record_output(
        self, save_path: str | None, video_prefix: str
    ) -> tuple[str, str]:
        """Resolve the output directory and file name for viewer recording."""
        if save_path is None:
            output_dir = os.path.join(os.getcwd(), "outputs", "videos")
            timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
            video_name = f"{video_prefix}_{timestamp}"
        else:
            output_dir = os.path.dirname(save_path) or os.getcwd()
            video_name = Path(os.path.basename(save_path)).stem
        return output_dir, video_name

    def is_window_recording(self) -> bool:
        """Check whether the viewer window is currently recording."""
        return self._window_record_state is not None

    def _build_window_record_pose_from_look_at(
        self,
        eye: Sequence[float],
        target: Sequence[float],
        up: Sequence[float] = (0.0, 0.0, 1.0),
    ) -> np.ndarray:
        """Build a camera pose matrix for the recorder from look-at inputs."""
        pose = look_at_to_pose(eye, target, up)[0].cpu().numpy()
        pose[:3, 1] = -pose[:3, 1]
        pose[:3, 2] = -pose[:3, 2]
        return np.asarray(pose, dtype=np.float32)

    def _resolve_window_record_pose(
        self, state: _WindowRecordState
    ) -> np.ndarray | None:
        """Resolve the camera pose used by the recorder for the current frame."""
        if state.pose_provider is not None:
            pose = state.pose_provider()
            return np.asarray(pose, dtype=np.float32)

        if state.fixed_pose is not None:
            return np.asarray(state.fixed_pose, dtype=np.float32)

        if self.viewer is not None:
            return np.asarray(self.viewer.get_pose_matrix(), dtype=np.float32)

        return None

    def _step_window_record(self, state: _WindowRecordState) -> int:
        """Capture frames in the render thread without blocking the UI loop."""
        if state.task_status != TASK_RETURN.TASK_LOOP:
            return state.task_status

        now = time.time()
        if now - state.last_capture_time < state.time_step:
            return state.task_status

        state.last_capture_time = now
        return self._capture_window_record_frame(state)

    def _capture_window_record_frame(self, state: _WindowRecordState) -> int:
        """Render one frame for the active recording session."""
        frame: np.ndarray | None = None
        pose = self._resolve_window_record_pose(state)
        if pose is not None and state.record_camera is not None:
            state.record_camera.set_world_pose(pose)
            state.record_camera.render()
            rgb = np.asarray(state.record_camera.get_rgb_map())
            if rgb.size != 0:
                frame = np.array(rgb[..., :3], copy=True, order="C")

        if frame is None:
            return state.task_status

        state.frames.append(frame)
        state.current_memory_bytes += frame.nbytes
        if state.current_memory_bytes > state.max_memory_bytes:
            logger.log_warning(
                "Viewer recording exceeded the configured memory budget. "
                "Press 'r' again to flush the buffered frames to disk."
            )
            state.task_status = TASK_RETURN.TASK_EXIT

        return state.task_status

    def _step_window_record_from_sim_update(
        self, state: _WindowRecordState, physics_dt: float
    ) -> int:
        """Capture recording frames based on simulation time progression."""
        if state.task_status != TASK_RETURN.TASK_LOOP:
            return state.task_status

        accumulated_sim_time = state.accumulated_sim_time + physics_dt
        if accumulated_sim_time + 1e-9 < state.time_step:
            state.accumulated_sim_time = accumulated_sim_time
            return state.task_status

        # Publish from the simulation thread only when a frame is due. The
        # render-thread recorder must not wait on its own render publication.
        self._ensure_render_state()
        status = self._capture_window_record_frame(state)
        state.accumulated_sim_time = max(0.0, accumulated_sim_time - state.time_step)
        return status

    def _save_window_record_worker(
        self,
        frames: list[np.ndarray],
        output_dir: str,
        video_name: str,
        save_kwargs: dict[str, object],
    ) -> None:
        """Encode buffered frames into a video file in a background thread."""
        from dexsim.utility import images_to_video

        try:
            os.makedirs(output_dir, exist_ok=True)
            images_to_video(
                images=frames,
                output_dir=output_dir,
                video_name=video_name,
                **save_kwargs,
            )
            logger.log_info(
                f"Viewer recording saved to {os.path.join(output_dir, video_name + '.mp4')}"
            )
        except Exception as exc:
            logger.log_error(f"Failed to save viewer recording: {exc}")

    def start_window_record(
        self,
        save_path: str | None = None,
        fps: int = 20,
        max_memory: int = 1024,
        video_prefix: str = "viewer_record",
        pose_provider: Callable[[], np.ndarray] | None = None,
        fixed_pose: np.ndarray | None = None,
        look_at: (
            tuple[
                Sequence[float],
                Sequence[float],
                Sequence[float],
            ]
            | None
        ) = None,
        use_sim_time: bool | None = None,
    ) -> bool:
        """Start asynchronously recording the simulation to a video buffer.

        The recorder can either follow the live viewer camera or run without a
        window by using a fixed pose or a pose callback supplied by the caller.

        Args:
            save_path: Optional output path for the recorded video.
            fps: Target output frames per second. Must be positive.
            max_memory: Maximum buffered frame memory in MB. Must be positive.
            video_prefix: File name prefix used when ``save_path`` is not provided.
            pose_provider: Optional callback that returns the current camera pose.
            fixed_pose: Optional fixed 4x4 camera pose matrix.
            look_at: Optional ``(eye, target, up)`` tuple used to derive a fixed pose.
            use_sim_time: Whether to capture frames from simulation time instead of
                wall time. Defaults to simulation time for Web-follow and headless
                recordings. Web-follow recordings require simulation time so the
                observation camera is read on the World creator thread.

        Returns:
            bool: True if recording starts successfully, otherwise False.

        Raises:
            ValueError: If a Web-follow recording requests wall-clock capture.
        """
        if getattr(getattr(self, "_spawn_scene", None), "has_gaussians", False) is True:
            raise NotImplementedError(
                "Gaussian recording requires a managed Camera; native viewer recording has no capture-status contract."
            )

        if self.is_window_recording():
            logger.log_error(
                "A viewer recording session is already active. Stop it before starting a new recording."
            )
        if fps <= 0:
            logger.log_error(f"Viewer recording FPS must be positive, got {fps}.")
        if max_memory <= 0:
            logger.log_error(
                f"Viewer recording max_memory must be positive, got {max_memory}."
            )
        if pose_provider is not None and fixed_pose is not None:
            logger.log_error(
                "Recorder accepts only one explicit pose source: `pose_provider` or `fixed_pose`."
            )
        if pose_provider is not None and look_at is not None:
            logger.log_error(
                "Recorder accepts only one explicit pose source: `pose_provider` or `look_at`."
            )
        if fixed_pose is not None and look_at is not None:
            logger.log_error(
                "Recorder accepts only one explicit pose source: `fixed_pose` or `look_at`."
            )

        if look_at is not None:
            fixed_pose = self._build_window_record_pose_from_look_at(*look_at)

        if pose_provider is None and fixed_pose is None and self.viewer is None:
            logger.log_warning(
                "No simulation window available for viewer recording. "
                "Provide `pose_provider`, `fixed_pose`, or `look_at` to record in headless mode."
            )
            return False

        follows_web_viewer = (
            getattr(self, "_web_viewer", None) is not None
            and pose_provider is None
            and fixed_pose is None
        )
        if follows_web_viewer:
            if use_sim_time is False:
                raise ValueError(
                    "Web-follow recording requires use_sim_time=True because its "
                    "camera pose belongs to the World creator thread. For wall-time "
                    "recording, provide a fixed pose or a render-thread-safe pose_provider."
                )
            use_sim_time = True
        if use_sim_time is None:
            use_sim_time = self.viewer is None

        width = self.sim_config.width
        height = self.sim_config.height
        if self._window_record_camera is None:
            camera_name = f"viewer_record_camera_{self.instance_id}"
            self._window_record_camera = self._env.create_camera(
                camera_name, width, height
            )
        record_camera = self._window_record_camera
        if hasattr(record_camera, "is_open") and record_camera.is_open() is False:
            record_camera.open_camera()

        time_step = 1.0 / float(fps)
        output_dir, video_name = self._build_window_record_output(
            save_path, video_prefix
        )
        state = _WindowRecordState(
            time_step=time_step,
            max_memory_bytes=max_memory * 1024 * 1024,
            output_dir=output_dir,
            video_name=video_name,
            save_kwargs={"fps": fps},
            record_camera=record_camera,
            pose_provider=pose_provider,
            fixed_pose=(
                None if fixed_pose is None else np.asarray(fixed_pose, dtype=np.float32)
            ),
            capture_from_sim_update=use_sim_time,
            last_capture_time=time.time() - time_step,
        )

        if not state.capture_from_sim_update:

            def _window_record_loop(_: float) -> int:
                return self._step_window_record(state)

            state.loop_handle = self._world.thread_rt().add_loop(
                _window_record_loop, time_step
            )
        self._window_record_state = state

        follow_source = (
            "live viewer pose"
            if pose_provider is None and fixed_pose is None and self.viewer is not None
            else "custom pose source"
        )
        timing_source = (
            "simulation time" if state.capture_from_sim_update else "wall time"
        )
        save_target = os.path.join(output_dir, video_name + ".mp4")
        if self.viewer is not None:
            logger.log_info(
                f"Viewer recording started ({follow_source}, {timing_source}). Press 'r' again to stop and save to "
                f"{save_target}"
            )
        else:
            logger.log_info(
                f"Viewer recording started ({follow_source}, {timing_source}). Call `stop_window_record()` to save to "
                f"{save_target}"
            )
        return True

    def stop_window_record(self, save_path: str | None = None) -> bool:
        """Stop the active viewer recording and save frames in the background."""
        if self._window_record_state is None:
            logger.log_warning("No active viewer recording session found.")
            return False

        state = self._window_record_state
        state.task_status = TASK_RETURN.TASK_EXIT
        if save_path is not None:
            output_dir, video_name = self._build_window_record_output(
                save_path, "viewer_record"
            )
        else:
            output_dir, video_name = state.output_dir, state.video_name

        if state.record_camera is not None and hasattr(state.record_camera, "is_open"):
            if state.record_camera.is_open():
                state.record_camera.close_camera()

        frames = list(state.frames)
        self._window_record_state = None
        if len(frames) == 0:
            logger.log_warning(
                "Viewer recording stopped, but no frames were captured. Skipping video export."
            )
            return False

        self._window_record_save_threads = [
            thread for thread in self._window_record_save_threads if thread.is_alive()
        ]
        save_thread = threading.Thread(
            target=self._save_window_record_worker,
            args=(frames, output_dir, video_name, dict(state.save_kwargs)),
            daemon=False,
        )
        save_thread.start()
        self._window_record_save_threads.append(save_thread)
        logger.log_info(
            "Viewer recording stopped. Saving video to "
            f"{os.path.join(output_dir, video_name + '.mp4')} in background."
        )
        return True

    def wait_window_record_saves(self) -> None:
        """Wait for all background video export threads to finish."""
        for thread in self._window_record_save_threads:
            thread.join()
        self._window_record_save_threads = []

    def toggle_window_record(
        self,
        save_path: str | None = None,
        fps: int = 20,
        max_memory: int = 1024,
        video_prefix: str = "viewer_record",
    ) -> bool:
        """Toggle viewer recording on or off."""
        if self.is_window_recording():
            return self.stop_window_record(save_path=save_path)
        return self.start_window_record(
            save_path=save_path,
            fps=fps,
            max_memory=max_memory,
            video_prefix=video_prefix,
        )

    def enable_window_record_hotkey(
        self,
        save_path: str | None = None,
        fps: int = 20,
        max_memory: int = 1024,
        video_prefix: str = "viewer_record",
    ) -> bool:
        """Register the ``r`` key to start/stop viewer recording."""
        self._window_record_hotkey_cfg = {
            "save_path": save_path,
            "fps": fps,
            "max_memory": max_memory,
            "video_prefix": video_prefix,
        }
        if self.viewer is None:
            logger.log_warning(
                "No simulation window available yet. The viewer record hotkey will be registered after `open_window()`."
            )
            return False
        if self._window_record_input_control is not None:
            return True

        from dexsim.types import InputKey

        sim = self
        hotkey_cfg = dict(self._window_record_hotkey_cfg)

        class WindowRecordEvent(ObjectManipulator):
            def on_key_down(self, key):
                if key == InputKey.SCANCODE_R.value:
                    sim.toggle_window_record(**hotkey_cfg)

        self._window_record_input_control = WindowRecordEvent()
        self.viewer.add_input_control(self._window_record_input_control)
        logger.log_info(
            "Viewer record hotkey registered. Press 'r' to start/stop recording."
        )
        return True

    @staticmethod
    def _window_camera_pose_to_look_at(
        pose: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convert a DexSim window model matrix to look-at vectors.

        DexSim stores the viewer camera model matrix with columns
        ``[right, up, -forward]``. The local camera up axis changes while the
        viewer orbits, but ``Windows.set_look_at`` uses a world-up reference.
        Always use DexSim's default Z-up vector so a captured snippet retains
        the standard viewer controls.

        Args:
            pose: A 4x4 homogeneous viewer camera pose matrix.

        Returns:
            The ``(eye, look_at, up)`` vectors accepted by
            ``Windows.set_look_at``.

        Raises:
            ValueError: If ``pose`` is not a 4x4 homogeneous matrix.
        """
        matrix = np.asarray(pose, dtype=np.float64)
        if matrix.shape != (4, 4):
            raise ValueError(
                f"Window camera pose must have shape (4, 4), got {matrix.shape}."
            )
        eye = matrix[:3, 3]
        look_at = eye - matrix[:3, 2]
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        return eye, look_at, up

    @staticmethod
    def _format_window_camera_pose(
        pose: np.ndarray, convert_to_look_at: bool = True
    ) -> str:
        """Format a DexSim window pose as an executable Python snippet.

        Args:
            pose: A 4x4 homogeneous viewer camera pose matrix.
            convert_to_look_at: Print a ``set_look_at`` call when true;
                otherwise print the raw pose matrix.

        Returns:
            An executable Python snippet containing the camera pose.

        Raises:
            ValueError: If ``pose`` is not a 4x4 homogeneous matrix.
        """
        matrix = np.asarray(pose, dtype=np.float64)
        if matrix.shape != (4, 4):
            raise ValueError(
                f"Window camera pose must have shape (4, 4), got {matrix.shape}."
            )

        def _format_float(value: float) -> str:
            if abs(value) < 1e-12:
                return "0.0"
            formatted = format(value, ".8g")
            if "e" not in formatted and "." not in formatted:
                formatted += ".0"
            return formatted

        def _vector_literal(vector: np.ndarray) -> str:
            values = ", ".join(_format_float(float(value)) for value in vector)
            return f"np.array([{values}], dtype=np.float32)"

        if convert_to_look_at:
            eye, look_at, up = SimulationManager._window_camera_pose_to_look_at(matrix)
            return (
                "window.set_look_at("
                f"eye={_vector_literal(eye)}, "
                f"look_at={_vector_literal(look_at)}, "
                f"up={_vector_literal(up)})"
            )

        rows = ",\n    ".join(
            "[" + ", ".join(_format_float(float(value)) for value in row) + "]"
            for row in matrix
        )
        return f"window_pose = np.array([\n    {rows}\n], dtype=np.float32)"

    def print_window_camera_pose(self, convert_to_look_at: bool = True) -> str | None:
        """Print the current viewer camera pose as reusable Python code.

        Args:
            convert_to_look_at: Print ``window.set_look_at(...)`` by default.
                Set false to print the raw 4x4 pose matrix instead.

        Returns:
            The printed snippet, or ``None`` when no viewer window is open.
        """
        if self.viewer is None:
            logger.log_warning("No simulation window available to print its pose.")
            return None

        pose = np.asarray(self.viewer.get_pose_matrix(), dtype=np.float32)
        snippet = self._format_window_camera_pose(pose, convert_to_look_at)
        print(snippet)
        return snippet

    def enable_window_camera_pose_hotkey(self, convert_to_look_at: bool = True) -> bool:
        """Register ``p`` to print the current viewer camera pose.

        Args:
            convert_to_look_at: Print a ``window.set_look_at(...)`` call when
                true, which is the default. Set false to print the raw matrix.

        Returns:
            Whether the control is registered on an available window.
        """
        self._window_camera_pose_hotkey_cfg = {"convert_to_look_at": convert_to_look_at}
        if self.viewer is None:
            logger.log_warning(
                "No simulation window available yet. The camera pose print "
                "hotkey will be registered after `open_window()`."
            )
            return False
        if self._window_camera_pose_input_control is not None:
            return True

        from dexsim.types import InputKey

        sim = self
        hotkey_cfg = dict(self._window_camera_pose_hotkey_cfg)

        class WindowCameraPoseEvent(ObjectManipulator):
            def on_key_down(self, key):
                if key == InputKey.SCANCODE_P.value:
                    sim.print_window_camera_pose(**hotkey_cfg)

        self._window_camera_pose_input_control = WindowCameraPoseEvent()
        self.viewer.add_input_control(self._window_camera_pose_input_control)
        logger.log_info(
            "Camera pose print hotkey registered. Press 'p' to print the "
            "current viewer pose."
        )
        return True

    def create_visual_material(self, cfg: VisualMaterialCfg) -> VisualMaterial:
        """Create a visual material with given configuration.

        Args:
            cfg (VisualMaterialCfg): configuration for the visual material.

        Returns:
            VisualMaterial: the created visual material instance handle.
        """

        self._require_native_renderer("Native visual materials")
        cfg = cfg.replace(uid=cfg.uid or f"visual_material_{uuid4().hex}")
        descriptor = _material_desc_from_cfg(cfg, cfg.uid)
        definitions = self._spawn_scene.builder.materials
        registered = self._spawn_scene._material_definition(cfg.uid)
        if registered is not None and registered != descriptor:
            raise ValueError(f"Conflicting visual material definition for {cfg.uid!r}.")
        if cfg.uid in self._visual_materials:
            existing = self._visual_materials[cfg.uid]
            if _material_desc_from_cfg(existing.cfg, cfg.uid) != descriptor:
                raise ValueError(
                    f"Conflicting visual material definition for {cfg.uid!r}."
                )
            return existing

        if cfg.preset is not None or cfg.parameters:
            self._spawn_scene._resolve_materials({cfg.uid: descriptor})
            mat, native_inst = self._spawn_scene._material_resources.resolve(descriptor)
            visual_mat = VisualMaterial(
                cfg, mat, initialize_default=False, mat_inst=native_inst
            )
        else:
            mat: Material | None = self._env.find_material(cfg.uid)
            initialize_default = mat is None or registered is None
            if mat is None:
                mat = self._env.create_pbr_material(cfg.uid, True)
            visual_mat = VisualMaterial(cfg, mat, initialize_default=initialize_default)
            definitions[cfg.uid] = descriptor
        self._visual_materials[cfg.uid] = visual_mat
        return visual_mat

    def get_visual_material(self, uid: str) -> VisualMaterial | None:
        """Get visual material by UID.

        Args:
            uid (str): uid of visual material.
        """
        if uid not in self._visual_materials:
            logger.log_warning(f"Visual material {uid} not found.")
            return None

        return self._visual_materials[uid]

    def clean_materials(self) -> None:
        """Clear runtime wrappers and ask the native owner to release unused materials.

        Explicit material definitions remain reserved in the Scene for the World
        lifetime. Cleaning does not permit a conflicting definition to replace a
        UID that declarations or live native handles may still reference.
        """
        self._visual_materials = {}
        if self._env:
            self._env.clean_materials()

    def reset_objects_state(
        self,
        env_ids: Sequence[int] | None = None,
        excluded_uids: Sequence[str] | None = None,
        *,
        excluded_sensor_uids: Sequence[str] | None = None,
    ) -> None:
        """Reset the state of the simulated assets given the environment IDs and excluded UIDs.

        Cable, plasticity, material-point and deformable attachment/control scenes restore each selected environment through
        one native episode reset. This restores every physical asset in those
        environments and the native solver history while preserving global time.
        When only cables or plastic deformables remain selected, their object reset can preserve excluded robots and background. Other partial physical resets require backend support. Both backends restore the
        declared activation and frames of constraints touching a reset owner.
        Exclude both owners to leave a constraint unchanged.

        Args:
            env_ids (Sequence[int] | None): The environment IDs to reset. If None, reset all environments.
            excluded_uids (Sequence[str] | None): List of asset UIDs to exclude from resetting. If None, reset all assets.
            excluded_sensor_uids: Sensor UIDs to exclude without excluding
                physical assets with the same UID.
        """
        excluded_uids = set(excluded_uids) if excluded_uids is not None else set()
        excluded_sensor_uids = set(excluded_sensor_uids or ())
        has_constraints = bool(getattr(self, "_constraints", None))
        if has_constraints:
            env_ids = self._normalize_env_ids(env_ids, self.num_envs)
        reset_ids = self.physics._reset_scene_state(env_ids, excluded_uids)
        if reset_ids is not None:
            if has_constraints:
                self._reset_rigid_constraints(reset_ids, excluded_uids)
            # The backend restored physical state and solver history.
            if reset_ids:
                for uid, visual in getattr(self, "_visual_objects", {}).items():
                    if uid not in excluded_uids and visual.is_spawn_bound:
                        visual.reset(reset_ids)
                for uid, light in self._lights.items():
                    if uid not in excluded_uids:
                        light.reset(reset_ids)
                for uid, sensor in self._sensors.items():
                    if uid not in excluded_uids and uid not in excluded_sensor_uids:
                        sensor.reset(reset_ids)
                        if isinstance(sensor, BaseSensor):
                            sensor._invalidate_samples(reset_ids)
            return
        articulation_uids = tuple(self._robots) + tuple(self._articulations)
        reset_articulation_uids = tuple(
            uid for uid in articulation_uids if uid not in excluded_uids
        )
        use_coordinated_newton_clear = bool(
            self.physics.name == "newton" and reset_articulation_uids
        )
        excluded_articulation_uids = excluded_uids.intersection(articulation_uids)
        solver_type = getattr(self.physics, "solver_type", None)
        requires_complete_world_clear = solver_type in {
            None,
            "mujoco_warp",
            "dexuni",
        }
        if (
            use_coordinated_newton_clear
            and requires_complete_world_clear
            and excluded_articulation_uids
        ):
            raise NotImplementedError(
                "Resetting selected worlds with excluded Newton articulations "
                "is unsupported because solver state must be cleared for every "
                "articulation in each selected world."
            )
        newton_articulation_batch = None
        if use_coordinated_newton_clear:
            newton_articulation_batch = self._newton_articulation_reset_batch(
                reset_articulation_uids,
                env_ids,
            )
        sparse_reset = use_coordinated_newton_clear and _requires_mujoco_reset(
            self.spawn_result
        )
        if use_coordinated_newton_clear:
            # Reject unsupported writes before resetting any sibling assets.
            newton_articulation_batch.check_state(
                "root_pose", "joint_position", clear_dynamics=True
            )
        if not sparse_reset:
            for group in (self._robots, self._articulations):
                for uid, obj in group.items():
                    if uid in excluded_uids:
                        continue
                    if use_coordinated_newton_clear:
                        obj.reset(env_ids, clear_dynamics=False)
                    else:
                        obj.reset(env_ids)
        for uid, visual in getattr(self, "_visual_objects", {}).items():
            if uid not in excluded_uids and visual.is_spawn_bound:
                visual.reset(env_ids)
        for uid, rigid_obj in self._rigid_objects.items():
            if uid not in excluded_uids:
                rigid_obj.reset(env_ids)
        for uid, rigid_obj_group in self._rigid_object_groups.items():
            if uid not in excluded_uids:
                rigid_obj_group.reset(env_ids)
        # Sparse MuJoCo takes its next input from the solver. Commit the selected
        # worlds only after all free rigid bodies have written their reset state.
        if sparse_reset:
            actors = {**self._robots, **self._articulations}
            _reset_mujoco_articulations(
                newton_articulation_batch,
                [actors[uid] for uid in reset_articulation_uids],
                env_ids,
            )
        if has_constraints:
            self._reset_rigid_constraints(env_ids, excluded_uids)
        for uid, fluid_obj in self._fluid_objects.items():
            if uid not in excluded_uids:
                fluid_obj.reset(env_ids)
        for uid, deformable_obj in self._deformable_objects.items():
            if uid not in excluded_uids:
                deformable_obj.reset(env_ids)
        for uid, light in self._lights.items():
            if uid not in excluded_uids:
                light.reset(env_ids)
        for uid, sensor in self._sensors.items():
            if uid not in excluded_uids and uid not in excluded_sensor_uids:
                sensor.reset(env_ids)
                if isinstance(sensor, BaseSensor):
                    sensor._invalidate_samples(env_ids)
        if use_coordinated_newton_clear and not sparse_reset:
            self._clear_newton_articulation_dynamics(newton_articulation_batch)

    def _write_mujoco_world_states(
        self,
        states: dict[str, dict[str, torch.Tensor]],
        env_ids: Sequence[int] | None = None,
    ) -> None:
        """Commit recorded or calibrated states with one clear per solver world."""
        actors = {**self._robots, **self._articulations}
        # The writer updates the supplied prefix and preserves the remaining
        # world members, including their independent drive targets.
        names = list(states)
        names.extend(uid for uid in actors if uid not in states)
        selected = [actors[uid] for uid in states]
        batch = self._newton_articulation_reset_batch(names, env_ids)
        _write_mujoco_articulations(
            batch,
            selected,
            selected[0]._resolve_env_ids(env_ids),
            list(states.values()),
        )

    def _newton_articulation_reset_batch(
        self,
        articulation_uids: Sequence[str],
        env_ids: Sequence[int] | None,
    ) -> Any:
        """Create the complete Newton articulation batch for selected worlds."""
        result = self.spawn_result
        if result is None:
            raise RuntimeError(
                "Newton articulation reset requires a prepared Spawn scene."
            )
        selected_env_ids = (
            list(range(self.num_envs))
            if env_ids is None
            else torch.as_tensor(env_ids, dtype=torch.long).reshape(-1).tolist()
        )
        invalid_env_ids = [
            env_id
            for env_id in selected_env_ids
            if env_id < 0 or env_id >= self.num_envs
        ]
        if invalid_env_ids:
            raise IndexError(
                f"Environment selection {invalid_env_ids} is outside "
                f"[0, {self.num_envs})."
            )
        handles = []
        for uid in articulation_uids:
            uid_handles = self._spawn_scene.handles(uid)
            if len(uid_handles) != self.num_envs:
                raise RuntimeError(
                    f"Articulation {uid!r} exposes {len(uid_handles)} Spawn "
                    f"handles for {self.num_envs} environments."
                )
            handles.extend(uid_handles[env_id] for env_id in selected_env_ids)
        return result.create_articulation_batch(handles)

    @staticmethod
    def _clear_newton_articulation_dynamics(batch: Any) -> None:
        """Clear complete native articulation state for selected worlds."""
        status = batch.clear_dynamics()
        if isinstance(status, Integral) and status < 0:
            raise RuntimeError(
                "DexSim Scene articulation clear_dynamics failed with "
                f"status {status}."
            )

    def clear_articulation_dynamics(
        self,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        """Clear dynamic state and solver history for all articulations in selected worlds.

        Args:
            env_ids: Environment indices whose articulation dynamics should be cleared.
                Defaults to all environments when ``None``.
        """
        articulation_uids = tuple(self._robots) + tuple(self._articulations)
        if not articulation_uids:
            return
        if self.physics.name == "newton":
            batch = self._newton_articulation_reset_batch(articulation_uids, env_ids)
            self._clear_newton_articulation_dynamics(batch)
            return
        ids = (
            None
            if env_ids is None
            else torch.as_tensor(env_ids, dtype=torch.long).reshape(-1).tolist()
        )
        for robot in self._robots.values():
            robot.clear_dynamics(env_ids=ids)
        for articulation in self._articulations.values():
            articulation.clear_dynamics(env_ids=ids)

    def export_usd(self, fpath: str) -> bool:
        """Export the current simulation scene to a USD file.

        Args:
            fpath (str): The file path to save the USD file.

        Returns:
            bool: True if export is successful, False otherwise.
        """
        try:
            # DexSim registers USD export methods when the optional kit is imported.
            import dexsim.kit.usd

            self._env.export_to_usd_file(fpath)
            logger.log_info(f"Simulation scene exported to USD file: {fpath}")
            return True
        except Exception as e:
            logger.log_error(f"Failed to export simulation scene to USD: {e}")
            return False

    @staticmethod
    def wait_scene_destruction(
        timeout_ms: int = 10000, *, raise_on_timeout: bool = False
    ) -> None:
        """Wait for all native Worlds after releasing the last manager.

        Args:
            timeout_ms: Maximum polling duration in milliseconds.
            raise_on_timeout: Raise TimeoutError instead of logging a warning.
        """
        if dexsim.get_world_num() == 0:
            return

        # Live Worlds may still be held by cycles; release them before polling.
        gc.collect()

        import time

        wait_times = 0
        scene_count = dexsim.get_world_num()
        max_loops = timeout_ms // 10
        while scene_count > 0 and wait_times < max_loops:
            # Another owner may have started after the last-manager check.
            if raise_on_timeout and SimulationManager._instances:
                return
            time.sleep(0.01)
            scene_count = dexsim.get_world_num()
            wait_times += 1
            if wait_times % 50 == 0:
                from embodichain.utils import logger

                logger.log_info(
                    f"Waiting for dexsim.World scenes to destruct. Remaining scenes: {scene_count}"
                )
        if scene_count > 0:
            from embodichain.utils import logger

            message = f"Scene destruction wait timeout, {scene_count} C++ scene(s) still alive!"
            if raise_on_timeout:
                raise TimeoutError(message)
            logger.log_warning(message)

    def close(self) -> None:
        """Release this manager synchronously and return to the caller.

        A successful close is idempotent. A failed close reports its error
        again without repeating a partially completed native teardown.
        Release borrowed Scene views and stop consumers before closing.
        Prefer a context manager around a function that owns those views.

        Raises:
            TimeoutError: If native Worlds remain after closing the last manager.
        """
        with self._close_lock:
            if self._closed:
                if self._close_error is not None:
                    raise self._close_error
                return

            # Claim ownership before callbacks can re-enter close().
            self._closed = True
            self._is_constructed = False
            try:
                self._release_resources()
                # Let the teardown frame release its native references first.
                gc.collect()
                if not SimulationManager._instances:
                    self.wait_scene_destruction(raise_on_timeout=True)
            except BaseException as error:
                self._close_error = error
                raise

    def _release_resources(self) -> None:
        """Stop consumers before releasing their backing Scene and World."""
        viewer_error = None
        try:
            try:
                self.stop_visualization()
            except BaseException as error:
                _clear_failure_frames(error)
                viewer_error = error
            self._web_camera_group = None
            self._release_world()
        except BaseException as error:
            if viewer_error is not None:
                error.add_note(f"Viewer shutdown also failed: {viewer_error!r}")
            raise
        finally:
            self._unregister()
        if viewer_error is not None:
            raise viewer_error

    def _release_world(self) -> None:
        """Release child references before their owning native resources."""
        # Release caller-retained group callbacks and native meshes before arenas.
        for group in tuple(getattr(self, "_marker_groups", {}).values()):
            group.remove()
        if getattr(self, "_native_markers", None) is not None:
            self._native_markers.close()
            self._native_markers = None
        # Clean up all gizmos before destroying the simulation
        for uid in list(self._gizmos.keys()):
            self.disable_gizmo(uid)

        if self.is_window_recording():
            self.stop_window_record()
        self.wait_window_record_saves()

        # Stop the render loop before releasing scene resources. Vulkan window
        # presentation may otherwise continue acquiring swapchain images while
        # Env::Clean tears down render objects used by the in-flight frame.
        if getattr(self, "is_window_opened", False):
            self.close_window()

        # Release backend-owned views before Scene closes the native
        # resources that back them. Newton also synchronizes its device here.
        for name in tuple(getattr(self, "_constraints", {})):
            self.delete_rigid_constraint(name)
        self.physics.prepare_for_teardown()

        # Render-only cameras may be attached to Spawn articulation link
        # nodes. Remove their Arena views before closing Scene, which
        # releases those parent nodes, and before World.quit releases their
        # CameraGroups.
        for sensor in list(getattr(self, "_sensors", {}).values()):
            try:
                self._release_sensor(sensor)
            except Exception as error:
                logger.log_warning(
                    f"Failed to destroy sensor {getattr(sensor, 'uid', None)!r}: "
                    f"{error!r}"
                )

        for light in getattr(self, "_lights", {}).values():
            light.destroy()

        if self._spawn_scene is not None:
            # Release result-scoped batches/facades before closing the
            # Scene and, finally, the World that owns native resources.
            for registry_name in (
                "_visual_objects",
                "_rigid_objects",
                "_rigid_object_groups",
                "_deformable_objects",
                "_fluid_objects",
                "_cable_objects",
                "_articulations",
                "_robots",
            ):
                for asset in getattr(self, registry_name, {}).values():
                    if isinstance(asset, VisualObject):
                        asset._release_spawn_references()
                    # Release parsed material wrappers before the native renderer.
                    for material_attr in (
                        "_visual_material",
                        "_original_visual_material",
                        "_original_visual_material_inst",
                    ):
                        if hasattr(asset, material_attr):
                            setattr(asset, material_attr, [])
                    if hasattr(asset, "_data"):
                        asset._data = None
                    if hasattr(asset, "_spawn_result"):
                        asset._spawn_result = None
                    if hasattr(asset, "_entities"):
                        asset._entities = []

        # Drop facade-owned references before collecting their wrapper cycles.
        # Otherwise those cycles can survive until a later GC, after Scene
        # has destroyed the native resources backing the views.
        getattr(self, "_partitioned_particle_meshes", {}).clear()
        getattr(self, "_material_point_cuts", {}).clear()
        getattr(self, "_deformable_controls", {}).clear()
        gc.collect()

        if self._spawn_scene is not None:
            try:
                self._spawn_scene.close()
            finally:
                self._spawn_scene = None

        self.clean_materials()

        if self._env:
            self._env.clean()
        if self._world:
            self._world.quit()

        # Helper to aggressively decouple C++ wrapped objects
        def _sever_wrapper_refs(obj_registry):
            if not hasattr(self, obj_registry):
                return
            registry = getattr(self, obj_registry)
            if not isinstance(registry, dict):
                return
            for uid, obj in registry.items():
                if hasattr(obj, "_world"):
                    obj._world = None
                if hasattr(obj, "_ps"):
                    obj._ps = None
                if hasattr(obj, "_env"):
                    obj._env = None
                if hasattr(obj, "_entities"):
                    obj._entities = []
            registry.clear()

        _sever_wrapper_refs("_gizmos")
        _sever_wrapper_refs("_markers")
        _sever_wrapper_refs("_visual_objects")
        _sever_wrapper_refs("_rigid_objects")
        _sever_wrapper_refs("_constraints")
        _sever_wrapper_refs("_rigid_object_groups")
        _sever_wrapper_refs("_deformable_objects")
        _sever_wrapper_refs("_fluid_objects")
        _sever_wrapper_refs("_cable_objects")
        _sever_wrapper_refs("_articulations")
        _sever_wrapper_refs("_robots")
        _sever_wrapper_refs("_sensors")
        _sever_wrapper_refs("_lights")

        # Explicitly clear Python references to trigger C++ object destructors
        self._env = None
        self._world = None
        for directory in getattr(self, "_urdf_attachment_dirs", ()):
            directory.cleanup()
        self._default_plane = None

        # Clear all remaining Python owners before the post-World collection.
        # Collecting both here and after these clears scans the same live heap.
        self._visual_materials.clear()
        self._texture_cache.clear()
        self._arenas.clear()
        self._markers.clear()
        self._gizmos.clear()
        self._constraints.clear()


def get_physics_scene(instance_id: int = 0):
    """Return the active physics scene from a SimulationManager instance.

    This is the unified EmbodiChain access point for code that previously
    reached through ``dexsim.default_world().get_physics_scene()``.
    """
    return SimulationManager.get_instance(instance_id).get_physics_scene()
