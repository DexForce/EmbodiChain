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
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from dexsim.types import ThreadMode

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    DefaultPhysicsCfg,
    NewtonPhysicsCfg,
    PhysicsBackendCfg,
    RenderCfg,
    WindowCameraPoseCfg,
    WindowCaptureCfg,
)
from embodichain.lab.sim.physics import (
    DefaultPhysicsBackend,
    NewtonPhysicsBackend,
    make_physics_backend,
)
from embodichain.lab.sim.physics import newton as newton_physics
from embodichain.lab.sim import sim_manager

pytestmark = pytest.mark.no_sim


def test_simulation_manager_cfg_uses_default_physics_cfg() -> None:
    cfg = SimulationManagerCfg()

    assert type(cfg.physics_cfg) is DefaultPhysicsCfg


@pytest.mark.no_sim
def test_newton_physics_cfg_owns_backend_device_default() -> None:
    """The concrete Newton default shadows the generic backend default."""
    assert PhysicsBackendCfg().device == "cpu"
    assert DefaultPhysicsCfg().device == "cpu"
    assert NewtonPhysicsCfg().device == "cuda:0"
    assert SimulationManagerCfg(physics_cfg=NewtonPhysicsCfg()).device == "cuda:0"
    assert (
        SimulationManagerCfg(physics_cfg=NewtonPhysicsCfg(), sim_device=None).device
        == "cuda:0"
    )
    assert SimulationManagerCfg(physics_config=NewtonPhysicsCfg()).device == "cuda:0"


def test_physics_runtime_fields_are_stored_on_physics_cfg() -> None:
    cfg = SimulationManagerCfg(
        headless=True,
        physics_dt=0.02,
        device=torch.device("cpu"),
    )

    assert cfg.physics_dt == 0.02
    assert cfg.device == torch.device("cpu")
    assert cfg.physics_cfg.physics_dt == 0.02
    assert cfg.physics_cfg.device == torch.device("cpu")

    serialized = cfg.to_dict()
    assert "physics_dt" not in serialized
    assert "device" not in serialized
    assert serialized["physics_cfg"]["physics_dt"] == 0.02
    assert serialized["physics_cfg"]["device"] == torch.device("cpu")


def test_simulation_manager_cfg_keeps_legacy_physics_accessors() -> None:
    cfg = SimulationManagerCfg(physics_cfg=NewtonPhysicsCfg())

    cfg.physics_dt = 0.005
    cfg.device = "cuda:0"

    assert cfg.physics_cfg.physics_dt == 0.005
    assert cfg.physics_cfg.device == "cuda:0"


def test_simulation_manager_cfg_explicit_cpu_overrides_newton_default() -> None:
    """An explicit runtime device has the same meaning for every backend."""
    cfg = SimulationManagerCfg(
        physics_cfg=NewtonPhysicsCfg(device="cuda:0"),
        device="cpu",
    )

    assert cfg.device == "cpu"
    assert cfg.physics_cfg.device == "cpu"


def test_simulation_manager_cfg_initializes_window_camera_pose() -> None:
    window_camera_pose = WindowCameraPoseCfg(
        enable_hotkey=False,
        convert_to_look_at=False,
    )

    cfg = SimulationManagerCfg(window_camera_pose=window_camera_pose)

    assert cfg.window_camera_pose == window_camera_pose


def test_simulation_manager_cfg_initializes_window_capture() -> None:
    cfg = SimulationManagerCfg()

    assert cfg.window_capture == WindowCaptureCfg()
    assert cfg.window_capture.enable_hotkey is True
    assert cfg.window_capture.hotkey.name == "SCANCODE_C"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("scene_construction", "legacy"),
        ("thread_mode", ThreadMode.RENDER_SHARE_ENGINE),
        ("cpu_num", 1),
    ],
)
def test_simulation_manager_cfg_rejects_removed_options(
    field: str, value: object
) -> None:
    cfg = SimulationManagerCfg()
    assert not hasattr(cfg, field)
    assert field not in cfg.to_dict()
    with pytest.raises(TypeError, match=field):
        SimulationManagerCfg(**{field: value})


def test_old_thread_arguments_cannot_bind_to_arena_settings() -> None:
    with pytest.raises(TypeError):
        SimulationManagerCfg(640, 480, True, None, 0, ThreadMode.RENDER_SHARE_ENGINE, 1)


@pytest.mark.parametrize("backend", [DefaultPhysicsCfg, NewtonPhysicsCfg])
def test_world_keeps_native_thread_policy(
    backend: type[PhysicsBackendCfg], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(SimulationManager, "_get_process_renderer", lambda: None)
    cfg = SimulationManagerCfg(
        headless=True,
        render_cfg=RenderCfg(renderer="no-render"),
        physics_cfg=backend(device="cpu"),
    )
    manager = object.__new__(SimulationManager)
    manager._material_cache_dir = tmp_path
    manager.physics = make_physics_backend(cfg.physics_cfg, manager)

    world = manager._convert_sim_config(cfg)

    assert world.thread_mode == ThreadMode.RENDER_SHARE_ENGINE
    assert world.cpu_num == 1


def test_newton_physics_cfg_uses_device() -> None:
    cfg = NewtonPhysicsCfg(device="cuda:1")

    serialized = cfg.to_dict()
    assert serialized["device"] == "cuda:1"
    assert serialized["physics_dt"] == 1.0 / 100.0
    assert "solver_type" not in serialized


@pytest.mark.no_sim
def test_newton_physics_cfg_preserves_dexsim_dexuni_default() -> None:
    from dexsim.engine.newton_physics import DexUniSolverCfg

    cfg = NewtonPhysicsCfg()

    dexsim_cfg = cfg.to_dexsim_cfg(gpu_id=0)

    assert isinstance(dexsim_cfg.solver_cfg, DexUniSolverCfg)
    assert dexsim_cfg.solver_cfg.solver_type == "dexuni"


@pytest.mark.no_sim
@pytest.mark.parametrize("form", ["direct", "registered", "mapping"])
def test_external_provider_options_do_not_require_unrelated_builtin_exports(
    monkeypatch, form
):
    from dexsim.engine import newton_physics
    from dexsim.engine.newton_physics import (
        ProviderNewtonSolverCfg,
        RegisteredNewtonSolverCfg,
    )

    options = {"checkpoint": "/models/example"}
    normalize = newton_physics.normalize_newton_solver_name
    # Unit-test conversion independently of this checkout's installation.
    # Actual entry-point discovery is covered by the installed-wheel probe.
    monkeypatch.setattr(
        newton_physics,
        "normalize_newton_solver_name",
        lambda name: name if name == "nerd" else normalize(name),
    )
    if form == "direct":
        solver = ProviderNewtonSolverCfg(
            provider_factory=lambda: object(), options=options
        )
    elif form == "registered":
        solver = RegisteredNewtonSolverCfg("nerd", options=options)
    else:
        solver = {"solver_type": "nerd", "options": options}
    monkeypatch.delattr(newton_physics, "DexUniSolverCfg")
    config = NewtonPhysicsCfg(solver_cfg=solver, collision_cfg=None)
    native = config.to_dexsim_cfg(0)
    assert native.solver_cfg.options == options
    if form == "direct":
        assert native.solver_cfg is config.solver_cfg
    else:
        assert native.solver_cfg.solver_type == "nerd"


@pytest.mark.no_sim
def test_registered_builtin_cannot_bypass_gradient_or_identity_guards(monkeypatch):
    from dexsim.engine.newton_physics import RegisteredNewtonSolverCfg
    from dexsim.engine import newton_physics

    normalize = newton_physics.normalize_newton_solver_name
    monkeypatch.setattr(
        newton_physics,
        "normalize_newton_solver_name",
        lambda name: name if name == "nerd" else normalize(name),
    )

    mjwarp_grad = NewtonPhysicsCfg(
        requires_grad=True,
        solver_cfg=RegisteredNewtonSolverCfg(
            "mjwarp", options={"use_mujoco_cpu": True}
        ),
    ).to_dexsim_cfg(0)
    assert mjwarp_grad.requires_grad is True
    assert mjwarp_grad.use_cuda_graph is False
    with pytest.raises(ValueError, match="requires_grad=False"):
        NewtonPhysicsCfg(
            requires_grad=True,
            solver_cfg=RegisteredNewtonSolverCfg("dexuni", options={"kernel": "cha"}),
        ).to_dexsim_cfg(0)
    with pytest.raises(ValueError, match="cannot override"):
        NewtonPhysicsCfg(
            solver_cfg=RegisteredNewtonSolverCfg(
                "mjwarp", options={"solver_type": "xpbd"}
            )
        ).to_dexsim_cfg(0)
    with pytest.raises(ValueError, match="belong in options"):
        NewtonPhysicsCfg(
            solver_cfg={"solver_type": "nerd", "checkpoint": "model"}
        ).to_dexsim_cfg(0)


@pytest.mark.no_sim
def test_default_ground_is_creation_owned_and_serialized():
    cfg = SimulationManagerCfg(enable_ground_plane=False)
    assert cfg.to_dict()["enable_ground_plane"] is False
    sim = object.__new__(SimulationManager)
    sim.sim_config = cfg
    sim._spawn_scene = MagicMock()
    sim._declare_spawn_default_plane()
    sim._spawn_scene.declare.assert_not_called()
    with pytest.raises(TypeError, match="boolean"):
        SimulationManagerCfg(enable_ground_plane="false")


@pytest.mark.no_sim
def test_newton_physics_cfg_forwards_cuda_default_to_dexsim() -> None:
    """The concrete Newton device default reaches the native config unchanged."""
    cfg = NewtonPhysicsCfg()

    dexsim_cfg = cfg.to_dexsim_cfg(gpu_id=0)

    assert dexsim_cfg.device == "cuda:0"


@pytest.mark.no_sim
@pytest.mark.parametrize("sync_to_renderer", [None, False, True])
def test_newton_physics_cfg_forwards_render_sync_policy(
    sync_to_renderer: bool | None,
) -> None:
    cfg = NewtonPhysicsCfg(sync_to_renderer=sync_to_renderer)

    dexsim_cfg = cfg.to_dexsim_cfg(gpu_id=0)

    assert dexsim_cfg.sync_to_dexsim is sync_to_renderer


@pytest.mark.no_sim
def test_newton_physics_cfg_requires_dexsim_dexuni_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dexsim.engine import newton_physics

    monkeypatch.delattr(newton_physics, "DexUniSolverCfg")

    with pytest.raises(
        ImportError,
        match="cannot import name 'DexUniSolverCfg'",
    ):
        NewtonPhysicsCfg().to_dexsim_cfg(gpu_id=0)


@pytest.mark.no_sim
@pytest.mark.parametrize(
    "solver_cfg",
    [None, {}, {"solver_type": "mujoco_warp"}, {"solver_type": "semi_implicit"}],
)
def test_newton_gradient_mode_allows_non_cha_solvers(solver_cfg) -> None:
    cfg = NewtonPhysicsCfg(solver_cfg=solver_cfg, requires_grad=True)

    native = cfg.to_dexsim_cfg(gpu_id=0)
    assert native.requires_grad is True
    assert native.use_cuda_graph is False


def test_adjoint_requires_a_capable_sdk(monkeypatch) -> None:
    from dexsim.engine import newton_physics

    monkeypatch.delattr(newton_physics, "MuJoCoAdjointCfg", raising=False)
    with pytest.raises(RuntimeError, match="MuJoCoAdjointCfg"):
        NewtonPhysicsCfg(requires_grad=True, solver_cfg={"adjoint": {}}).to_dexsim_cfg(
            0
        )


@pytest.mark.parametrize("form", ["native", "mapping", "registered"])
def test_newton_dexuni_adjoint_gradient_mode(form: str) -> None:
    from dexsim.engine import newton_physics

    options = {
        "kernel": "composed",
        "adjoint": {"precision": "mixed", "trainable_params": ["body_mass"]},
        "mujoco_options": {"njmax": 513},
    }
    if form == "native":
        solver = newton_physics.DexUniSolverCfg(
            adjoint=newton_physics.MuJoCoAdjointCfg(
                precision="mixed", trainable_params=("body_mass",)
            ),
            mujoco_options=dict(options["mujoco_options"]),
        )
    elif form == "registered":
        solver = newton_physics.RegisteredNewtonSolverCfg("dexuni", options=options)
    else:
        solver = {"solver_type": "dexuni", **options}

    cfg = NewtonPhysicsCfg(requires_grad=True, solver_cfg=solver)
    native = cfg.to_dexsim_cfg(0)
    assert native.requires_grad and not native.use_cuda_graph
    assert native.solver_cfg.adjoint.precision == "mixed"
    assert native.solver_cfg.adjoint.trainable_params == ("body_mass",)
    assert native.solver_cfg.mujoco_options["njmax"] == 528
    restored = NewtonPhysicsCfg(**cfg.to_dict()).to_dexsim_cfg(0)
    assert restored.solver_cfg.kernel == "composed"
    assert restored.solver_cfg.adjoint == native.solver_cfg.adjoint
    assert restored.solver_cfg.mujoco_options["njmax"] == 528
    assert options["mujoco_options"]["njmax"] == 513


def test_adjoint_auto_capacity_is_deferred_and_explicit_rows_do_not_wrap():
    options = {
        "solver_type": "dexuni",
        "adjoint": {
            "trainable_params": ["gravity"],
            "deterministic": True,
            "hfield_contact_mode": "surface",
        },
    }
    cfg = NewtonPhysicsCfg(requires_grad=True, solver_cfg=options)
    native = NewtonPhysicsCfg(**cfg.to_dict()).to_dexsim_cfg(0).solver_cfg
    assert native.mujoco_options.get("njmax") is None
    assert native.adjoint.deterministic
    assert native.adjoint.hfield_contact_mode == "surface"
    assert native.adjoint.trainable_params == ("gravity",)
    cfg = NewtonPhysicsCfg(
        requires_grad=True,
        solver_cfg={**options, "mujoco_options": {"njmax": np.uint8(250)}},
    )
    assert cfg.to_dexsim_cfg(0).solver_cfg.mujoco_options["njmax"] == 256


def test_newton_dexuni_adjoint_requires_matching_gradient_mode() -> None:
    with pytest.raises(ValueError, match="adjoint.*cha"):
        NewtonPhysicsCfg(
            requires_grad=True, solver_cfg={"kernel": "cha", "adjoint": {}}
        ).to_dexsim_cfg(0)
    with pytest.raises(ValueError, match="requires_grad=True"):
        NewtonPhysicsCfg(solver_cfg={"adjoint": {}}).to_dexsim_cfg(0)
    with pytest.raises(ValueError, match="CUDA device"):
        NewtonPhysicsCfg(
            device="cpu", requires_grad=True, solver_cfg={"adjoint": {}}
        ).to_dexsim_cfg(0)
    disabled = NewtonPhysicsCfg(
        requires_grad=True, solver_cfg={"adjoint": {"enabled": False}}
    ).to_dexsim_cfg(0)
    assert disabled.requires_grad is True
    assert disabled.use_cuda_graph is False
    assert disabled.solver_cfg.adjoint.enabled is False


def test_newton_physics_cfg_passes_warp_log_suppression() -> None:
    cfg = NewtonPhysicsCfg(suppress_warp_kernel_logs=False)

    dexsim_cfg = cfg.to_dexsim_cfg(gpu_id=0)

    assert dexsim_cfg.suppress_warp_kernel_logs is False


@pytest.mark.no_sim
@pytest.mark.parametrize("update_interval", [None, 4])
def test_newton_physics_cfg_forwards_collision_pipeline_update_interval(
    update_interval: int | None,
) -> None:
    cfg = NewtonPhysicsCfg(
        solver_cfg=None, collision_cfg={"update_interval": update_interval}
    )

    dexsim_cfg = cfg.to_dexsim_cfg(gpu_id=0)

    assert dexsim_cfg.collision_pipeline_cfg is not None
    assert dexsim_cfg.collision_pipeline_cfg.update_interval == update_interval
    assert not hasattr(cfg, "enable_collision_pipeline")
    assert not hasattr(cfg, "collision_pipeline_update_interval")


@pytest.mark.parametrize(
    ("physics_cfg", "expect_suppressed"),
    [
        (NewtonPhysicsCfg(), True),
        (NewtonPhysicsCfg(suppress_warp_kernel_logs=False), False),
        (DefaultPhysicsCfg(), False),
    ],
)
def test_warp_runtime_init_honors_newton_log_suppression(
    monkeypatch: pytest.MonkeyPatch,
    physics_cfg,
    expect_suppressed: bool,
) -> None:
    previous_log_level = sim_manager.wp.config.log_level
    observed_log_levels = []

    def fake_init() -> None:
        observed_log_levels.append(sim_manager.wp.config.log_level)

    monkeypatch.setattr(sim_manager.wp, "init", fake_init)
    try:
        sim_manager._initialize_warp_runtime(physics_cfg)
        expected_log_level = (
            sim_manager.wp.LOG_WARNING if expect_suppressed else previous_log_level
        )
        assert observed_log_levels == [expected_log_level]
        assert sim_manager.wp.config.log_level == previous_log_level
    finally:
        sim_manager.wp.config.log_level = previous_log_level


@pytest.mark.no_sim
def test_newton_warp_log_suppression_covers_world_update() -> None:
    previous_log_level = sim_manager.wp.config.log_level
    observed_log_levels = []

    class NoopProfiler:
        def section(self, *_args, **_kwargs):
            return nullcontext()

    class World:
        def update(self, _physics_dt: float, *, sync_to_dexsim: bool) -> None:
            observed_log_levels.append(sim_manager.wp.config.log_level)

    manager = SimpleNamespace(
        profiler=NoopProfiler(),
        prepare=lambda: None,
        is_physics_manually_update=True,
        sim_config=SimpleNamespace(
            physics_dt=0.01,
            physics_cfg=NewtonPhysicsCfg(),
            visualization=SimpleNamespace(backend="none"),
        ),
        update_gizmos=lambda: None,
        _world=World(),
        _visualization_sim_step=0,
        _visualization_sim_time=0.0,
        _pending_record_dt=0.0,
        _refresh_marker_attachments=lambda: None,
        _window_record_state=None,
        render_frame=lambda **_kwargs: nullcontext(),
        _log_scene_summary=lambda: None,
    )
    manager.physics = NewtonPhysicsBackend(manager)
    try:
        SimulationManager.update(manager, physics_dt=0.01, step=1)
        assert observed_log_levels == [sim_manager.wp.LOG_WARNING]
        assert sim_manager.wp.config.log_level == previous_log_level
    finally:
        sim_manager.wp.config.log_level = previous_log_level


@pytest.mark.no_sim
def test_newton_backend_exposes_resolved_solver_type() -> None:
    backend = NewtonPhysicsBackend(SimpleNamespace())
    world_config = SimpleNamespace(newton_cfg=None)
    sim_config = SimulationManagerCfg(
        physics_cfg=NewtonPhysicsCfg(
            device="cpu",
            solver_cfg={"solver_type": "xpbd"},
        ),
    )

    backend.configure_world(world_config, sim_config)

    assert backend.solver_type == "xpbd"
    assert world_config.newton_cfg.solver_cfg.solver_type == "xpbd"


@pytest.mark.no_sim
def test_newton_backend_reports_runtime_solver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = object()
    native_backend = SimpleNamespace(solver_type="xpbd")
    manager = SimpleNamespace(_world=world)
    backend = NewtonPhysicsBackend(manager)
    world_config = SimpleNamespace(newton_cfg=None)
    sim_config = SimulationManagerCfg(physics_cfg=NewtonPhysicsCfg(solver_cfg=None))
    monkeypatch.setattr(
        "dexsim.engine.newton_physics.backend_registry.get_newton_backend",
        lambda candidate: native_backend if candidate is world else None,
    )

    backend.configure_world(world_config, sim_config)

    assert world_config.newton_cfg.solver_cfg.solver_type == "dexuni"
    assert backend.solver_type == "xpbd"


def test_newton_teardown_releases_render_views_on_the_resolved_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    render_sync = MagicMock()
    newton_backend = SimpleNamespace(render_sync=render_sync)
    manager = SimpleNamespace(_world=object())
    backend = NewtonPhysicsBackend(manager)
    world_config = SimpleNamespace(newton_cfg=None)
    synchronize_device = MagicMock()
    sim_config = SimulationManagerCfg(
        gpu_id=2,
        physics_cfg=NewtonPhysicsCfg(device="cuda"),
    )
    monkeypatch.setattr(
        newton_physics.wp,
        "synchronize_device",
        synchronize_device,
    )
    from dexsim.engine.newton_physics import backend_registry

    monkeypatch.setattr(
        backend_registry,
        "get_newton_backend",
        lambda world: newton_backend if world is manager._world else None,
    )

    backend.configure_world(world_config, sim_config)
    backend.prepare_for_teardown()

    synchronize_device.assert_called_once_with("cuda:2")
    render_sync.clear.assert_called_once_with()


def test_newton_teardown_skips_cpu_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    render_sync = MagicMock()
    newton_backend = SimpleNamespace(render_sync=render_sync)
    manager = SimpleNamespace(_world=object())
    backend = NewtonPhysicsBackend(manager)
    world_config = SimpleNamespace(newton_cfg=None)
    synchronize_device = MagicMock()
    sim_config = SimulationManagerCfg(physics_cfg=NewtonPhysicsCfg(device="cpu"))
    monkeypatch.setattr(
        newton_physics.wp,
        "synchronize_device",
        synchronize_device,
    )
    from dexsim.engine.newton_physics import backend_registry

    monkeypatch.setattr(
        backend_registry,
        "get_newton_backend",
        lambda world: newton_backend if world is manager._world else None,
    )

    backend.configure_world(world_config, sim_config)
    backend.prepare_for_teardown()

    synchronize_device.assert_not_called()
    render_sync.clear.assert_called_once_with()


@pytest.mark.no_sim
@pytest.mark.parametrize("has_native_renderer", [True, False])
def test_newton_backend_uses_unified_render_sync_entry(
    monkeypatch: pytest.MonkeyPatch,
    has_native_renderer: bool,
) -> None:
    world = object()
    native_backend = SimpleNamespace(sync_to_dexsim=MagicMock())
    lookup = MagicMock(
        side_effect=lambda candidate: native_backend if candidate is world else None
    )
    monkeypatch.setattr(
        "dexsim.engine.newton_physics.backend_registry.get_newton_backend",
        lookup,
    )
    backend = NewtonPhysicsBackend(
        SimpleNamespace(has_native_renderer=has_native_renderer)
    )

    backend.sync_render_state(SimpleNamespace(world=world))

    if has_native_renderer:
        lookup.assert_called_once_with(world)
        native_backend.sync_to_dexsim.assert_called_once_with(world)
    else:
        lookup.assert_not_called()
        native_backend.sync_to_dexsim.assert_not_called()


@pytest.mark.parametrize(
    ("device", "initializes_direct_gpu"),
    [(torch.device("cpu"), False), (torch.device("cuda"), True)],
)
def test_default_backend_prepares_runtime_for_device(
    device: torch.device,
    initializes_direct_gpu: bool,
) -> None:
    manager = SimpleNamespace(device=device, _world=MagicMock())
    backend = DefaultPhysicsBackend(manager)
    result = object()

    backend.prepare_spawn_runtime(result)

    if initializes_direct_gpu:
        manager._world.init_gpu_physics.assert_called_once_with()
    else:
        manager._world.init_gpu_physics.assert_not_called()


@pytest.mark.no_sim
def test_newton_physics_cfg_converts_mapping_solver_cfg_to_dexsim_cfg() -> None:
    from dexsim.engine.newton_physics import MJWarpSolverCfg

    cfg = NewtonPhysicsCfg(
        device="cuda",
        solver_cfg={
            "class_type": "MJWarpSolverCfg",
            "iterations": 12,
            "ls_iterations": 4,
            "use_mujoco_contacts": False,
            "enable_multiccd": True,
        },
    )

    dexsim_cfg = cfg.to_dexsim_cfg(gpu_id=2)

    assert dexsim_cfg.device == "cuda:2"
    assert isinstance(dexsim_cfg.solver_cfg, MJWarpSolverCfg)
    assert dexsim_cfg.solver_cfg.iterations == 12
    assert dexsim_cfg.solver_cfg.ls_iterations == 4
    assert dexsim_cfg.solver_cfg.use_mujoco_contacts is False
    assert dexsim_cfg.solver_cfg.enable_multiccd is True


@pytest.mark.no_sim
def test_dexuni_replicates_all_joint_ownership_across_arenas() -> None:
    cfg = NewtonPhysicsCfg(dexuni_mujoco_joints_per_arena=13)

    native = cfg.to_dexsim_cfg(gpu_id=0, num_envs=4)

    assert native.solver_cfg.solver_type == "dexuni"
    assert native.solver_cfg.mujoco_joints == tuple(range(52))


@pytest.mark.no_sim
def test_dexuni_per_arena_joint_ownership_rejects_explicit_selection() -> None:
    cfg = NewtonPhysicsCfg(
        dexuni_mujoco_joints_per_arena=13,
        solver_cfg={"solver_type": "dexuni", "mujoco_joints": (0,)},
    )

    with pytest.raises(ValueError, match="conflicts with an explicit selector"):
        cfg.to_dexsim_cfg(gpu_id=0)


@pytest.mark.no_sim
@pytest.mark.parametrize(
    "solver_mapping",
    [None, {}],
)
def test_newton_physics_cfg_preserves_automatic_dexuni_defaults(solver_mapping) -> None:
    from dexsim.engine.newton_physics import DexUniSolverCfg

    cfg = NewtonPhysicsCfg(solver_cfg=solver_mapping)

    dexsim_cfg = cfg.to_dexsim_cfg(gpu_id=0)

    assert isinstance(dexsim_cfg.solver_cfg, DexUniSolverCfg)
    assert dexsim_cfg.solver_cfg.contact_mode == "auto"
    assert dexsim_cfg.solver_cfg.mujoco_articulations is None


@pytest.mark.no_sim
@pytest.mark.parametrize(
    "solver_mapping",
    [
        {"solver_type": "auto"},
        {"class_type": "AutoSolverCfg"},
        {"solver_type": "unknown_solver"},
        {"class_type": "UnknownSolverCfg"},
    ],
)
def test_newton_physics_cfg_rejects_unknown_solver_names(solver_mapping) -> None:
    with pytest.raises(RuntimeError, match="Unsupported Newton solver type"):
        NewtonPhysicsCfg(solver_cfg=solver_mapping).to_dexsim_cfg(gpu_id=0)


@pytest.mark.no_sim
@pytest.mark.parametrize(
    "field,value", [("iterations", 8), ("step_rigid_bodies", False)]
)
def test_dexuni_rejects_legacy_flat_options(field, value) -> None:
    with pytest.raises(TypeError, match=field):
        NewtonPhysicsCfg(
            solver_cfg={"solver_type": "dexuni", field: value}
        ).to_dexsim_cfg(gpu_id=0)


@pytest.mark.no_sim
@pytest.mark.parametrize(
    ("config_key", "solver_name"),
    [("solver_type", "dexuni"), ("class_type", "DexUniSolverCfg")],
)
def test_newton_physics_cfg_accepts_dexuni_solver_mapping(
    config_key: str,
    solver_name: str,
) -> None:
    from dexsim.engine.newton_physics import DexUniSolverCfg

    cfg = NewtonPhysicsCfg(
        solver_cfg={
            config_key: solver_name,
            "joint_mode": "kinematic",
            "contact_mode": "auto",
            "vbd_options": {"iterations": 12},
        }
    )

    dexsim_cfg = cfg.to_dexsim_cfg(gpu_id=0)

    assert isinstance(dexsim_cfg.solver_cfg, DexUniSolverCfg)
    assert dexsim_cfg.solver_cfg.solver_type == "dexuni"
    assert dexsim_cfg.solver_cfg.joint_mode == "kinematic"
    assert dexsim_cfg.solver_cfg.contact_mode == "auto"
    assert dexsim_cfg.solver_cfg.mujoco_articulations is None
    assert dexsim_cfg.solver_cfg.vbd_options["iterations"] == 12


@pytest.mark.no_sim
def test_newton_physics_cfg_directly_accepts_dexsim_solver_cfg_object() -> None:
    from dexsim.engine.newton_physics import XPBDSolverCfg

    solver_cfg = XPBDSolverCfg(iterations=8, enable_restitution=True)
    cfg = NewtonPhysicsCfg(solver_cfg=solver_cfg)

    dexsim_cfg = cfg.to_dexsim_cfg(gpu_id=0)

    assert isinstance(dexsim_cfg.solver_cfg, XPBDSolverCfg)
    assert dexsim_cfg.solver_cfg.iterations == 8
    assert dexsim_cfg.solver_cfg.enable_restitution is True


def test_full_surface_contact_rejects_quoted_false() -> None:
    with pytest.raises(TypeError, match="enable_rigid_soft_full_surface_contact"):
        NewtonPhysicsCfg(
            collision_cfg={"enable_rigid_soft_full_surface_contact": "false"}
        )


def test_dexuni_cha_config_resolves_for_native_world_and_robot_preset() -> None:
    from dexsim.engine import newton_physics

    from embodichain.lab.sim.cfg import RobotCfg, RobotPresetCfg
    from embodichain.utils import configclass

    selection = {"solver_type": "dexuni", "kernel": "cha"}
    if not hasattr(newton_physics, "DexUniCHASolverCfg"):
        with pytest.raises(NotImplementedError, match="DexUniCHA"):
            NewtonPhysicsCfg(solver_cfg=selection).to_dexsim_cfg(gpu_id=0)
        return

    @configclass
    class _Preset(RobotPresetCfg):
        default: RobotCfg = RobotCfg(uid="portable")
        newton_dexuni: RobotCfg = RobotCfg(uid="composed")
        newton_dexunicha: RobotCfg = RobotCfg(uid="cha")

    for solver in (
        {**selection, "cha_options": {"nonlinear_iterations": 3}},
        newton_physics.RegisteredNewtonSolverCfg(
            "DexUniSolverCfg", options={"kernel": "cha"}
        ),
        newton_physics.DexUniSolverCfg(kernel="cha"),
        newton_physics.DexUniCHASolverCfg(nonlinear_iterations=7),
    ):
        cfg = NewtonPhysicsCfg(
            solver_cfg=solver,
            collision_cfg={"enable_rigid_soft_full_surface_contact": True},
        )
        backend = NewtonPhysicsBackend(SimpleNamespace())
        world = SimpleNamespace()
        backend.configure_world(world, SimulationManagerCfg(physics_cfg=cfg))
        assert backend.solver_type == "dexunicha"
        assert (
            world.newton_cfg.collision_pipeline_cfg.enable_rigid_soft_full_surface_contact
        )
        if isinstance(solver, dict):
            assert world.newton_cfg.solver_cfg.cha_options == {
                "nonlinear_iterations": 3
            }
        assert _Preset().resolve(cfg).uid == "cha"
        restored = NewtonPhysicsCfg(**cfg.to_dict())
        assert _Preset().resolve(restored).uid == "cha"
        native = restored.to_dexsim_cfg(gpu_id=0).solver_cfg
        assert native.kernel == "cha"
        if isinstance(solver, newton_physics.DexUniCHASolverCfg):
            assert native.cha_options["nonlinear_iterations"] == 7
    assert _Preset().resolve(NewtonPhysicsCfg()).uid == "composed"

    with pytest.raises(ValueError, match="requires a CUDA device"):
        NewtonPhysicsCfg(device="cpu", solver_cfg=selection).to_dexsim_cfg(gpu_id=0)
    with pytest.raises(ValueError, match="requires_grad=False"):
        NewtonPhysicsCfg(requires_grad=True, solver_cfg=selection).to_dexsim_cfg(
            gpu_id=0
        )
    with pytest.raises(ValueError, match="nonlinear_iterations"):
        NewtonPhysicsCfg(
            solver_cfg={**selection, "cha_options": {"nonlinear_iterations": 0}}
        ).to_dexsim_cfg(gpu_id=0)


@pytest.mark.no_sim
def test_newton_physics_cfg_direct_provider_skips_name_discovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dexsim.engine import newton_physics

    provider_cfg_type = getattr(newton_physics, "ProviderNewtonSolverCfg", None)
    if provider_cfg_type is None:
        pytest.skip("DexSim direct-provider configuration is unavailable")

    def unexpected_discovery() -> None:
        pytest.fail("A direct provider must not scan installed entry points")

    monkeypatch.setattr(
        "dexsim.engine.newton_physics.solver_extensions._entry_points",
        unexpected_discovery,
    )
    provider_cfg = provider_cfg_type(provider_factory=lambda: object())

    native = NewtonPhysicsCfg(solver_cfg=provider_cfg).to_dexsim_cfg(gpu_id=0)

    assert isinstance(native.solver_cfg, provider_cfg_type)
    assert native.solver_cfg.provider_factory is provider_cfg.provider_factory
    assert native.solver_cfg.options == provider_cfg.options


@pytest.mark.no_sim
def test_newton_physics_cfg_forwards_two_way_coupling() -> None:
    cfg = NewtonPhysicsCfg(
        collision_cfg=None,
        solver_cfg={
            "solver_type": "dexuni",
            "joint_mode": "dynamic",
            "coupling": "two_way",
            "coupling_options": {
                "mass_scale": 4.0,
                "proxy_relaxation": 0.5,
                "iterations": 2,
            },
            "mujoco_articulation_paths": ("arena_0/robot",),
            "vbd_options": {"iterations": 10},
        },
    )
    native = cfg.to_dexsim_cfg(gpu_id=0)
    assert native.collision_pipeline_cfg is None
    assert native.solver_cfg.joint_mode == "dynamic"
    assert native.solver_cfg.coupling == "two_way"
    assert native.solver_cfg.coupling_options == cfg.solver_cfg["coupling_options"]
    assert native.solver_cfg.mujoco_articulation_paths == ("arena_0/robot",)
    assert native.solver_cfg.vbd_options == {"iterations": 10}


@pytest.mark.no_sim
@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"joint_mode": "kinematic"}, "requires joint_mode='dynamic'"),
        ({"coupling_options": {"mass_scale": 0.0}}, "mass_scale"),
        ({"coupling_options": {"proxy_relaxation": 1.1}}, "proxy_relaxation"),
        ({"coupling_options": {"iterations": 0}}, "iterations"),
        ({"coupling_options": {"unknown": 1.0}}, "Unsupported"),
    ],
)
def test_newton_physics_cfg_preserves_native_two_way_validation(options, error) -> None:
    cfg = NewtonPhysicsCfg(
        solver_cfg={"solver_type": "dexuni", "coupling": "two_way", **options}
    )
    with pytest.raises(ValueError, match=error):
        cfg.to_dexsim_cfg(gpu_id=0)


@pytest.mark.no_sim
def test_two_way_full_surface_options_are_forwarded_to_native() -> None:
    cfg = NewtonPhysicsCfg(
        solver_cfg={
            "solver_type": "dexuni",
            "coupling": "two_way",
            "collision_options": {"enable_rigid_soft_full_surface_contact": True},
        }
    )
    native = cfg.to_dexsim_cfg(gpu_id=0)
    assert native.solver_cfg.coupling == "two_way"
    assert (
        native.solver_cfg.collision_options["enable_rigid_soft_full_surface_contact"]
        is True
    )


def test_enable_ground_plane_is_an_explicit_independent_boolean():
    assert SimulationManagerCfg().enable_ground_plane is True
    assert SimulationManagerCfg(enable_ground_plane=False).enable_ground_plane is False
    with pytest.raises(TypeError, match="enable_ground_plane"):
        SimulationManagerCfg(enable_ground_plane="false")


@pytest.mark.no_sim
@pytest.mark.parametrize("limits", ["auto", [4, 12, 24]])
def test_dexuni_nvmax_buckets_round_trip(limits):
    cfg = NewtonPhysicsCfg(
        solver_cfg={
            "solver_type": "dexuni",
            "mujoco_options": {"enable_sleeping": True, "nvmax_buckets": limits},
        }
    )
    restored = NewtonPhysicsCfg(**cfg.to_dict())
    options = restored.to_dexsim_cfg(gpu_id=0).solver_cfg.mujoco_options
    assert options["nvmax_buckets"] == limits
    assert options["enable_sleeping"]
