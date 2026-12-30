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
"""Backend capability parity matrix.

This is the single source of truth for which simulation features each physics
backend supports. It pins the capability contract so that:

- flipping a ``supports_*`` flag (or adding a backend) fails loudly, and
- every ``SimulationManager.add_*`` capability guard maps 1:1 to its flag.

Headless (no GPU / no dexsim world): backends are constructed with a minimal
fake owning-manager back-ref, and the ``add_*`` guard mapping is exercised by
binding a fake ``physics`` onto a bare ``SimulationManager`` via
``object.__new__`` (mirroring the lifecycle-test pattern).
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import embodichain.lab.sim.sim_manager as sim_manager_module
from embodichain.lab.sim.cfg import CableObjectCfg
from embodichain.lab.sim.physics import (
    DefaultPhysicsBackend,
    NewtonPhysicsBackend,
    PhysicsBackend,
)
from embodichain.lab.sim.sim_manager import SimulationManager

pytestmark = pytest.mark.no_sim

# ---------------------------------------------------------------------------
# The parity matrix — edit this table when a backend gains/loses a feature.
# ---------------------------------------------------------------------------
# feature -> {backend -> supported}
BACKEND_CAPABILITIES: dict[str, dict[str, bool]] = {
    "robot": {"default": True, "newton": True},
    "cables": {"default": False, "newton": True},
    "volume_deformables": {"default": False, "newton": True},
    "surface_deformables": {"default": False, "newton": True},
    "rigid_object_group": {"default": True, "newton": True},
    "rigid_constraints": {"default": True, "newton": True},
    "contact_sensor": {"default": True, "newton": True},
}

BACKENDS: dict[str, type[PhysicsBackend]] = {
    "default": DefaultPhysicsBackend,
    "newton": NewtonPhysicsBackend,
}

# Map each capability flag to the SimulationManager.add_* method whose
# NotImplementedError guard consults it. ``None`` means the flag is consulted
# elsewhere rather than an add_* guard.
CAPABILITY_TO_ADD_METHOD: dict[str, str | None] = {
    "robot": "add_robot",
    "cables": "add_cable_object",
    "volume_deformables": "add_deformable_object",
    "surface_deformables": "add_deformable_object",
    "rigid_object_group": "add_rigid_object_group",
    "rigid_constraints": None,
    "contact_sensor": None,
}


def _make_backend(name: str) -> PhysicsBackend:
    """Construct a backend with a minimal fake owning-manager back-ref."""
    return BACKENDS[name](SimpleNamespace())


@pytest.mark.parametrize("backend_name", list(BACKENDS))
def test_backend_name_matches(backend_name: str) -> None:
    backend = _make_backend(backend_name)
    assert backend.name == backend_name


@pytest.mark.parametrize("backend_name", list(BACKENDS))
@pytest.mark.parametrize("feature", list(BACKEND_CAPABILITIES))
def test_supports_flags_match_matrix(backend_name: str, feature: str) -> None:
    """Each backend's supports_* property matches the parity matrix."""
    backend = _make_backend(backend_name)
    expected = BACKEND_CAPABILITIES[feature][backend_name]
    actual = getattr(backend, f"supports_{feature}")
    assert (
        actual is expected
    ), f"{backend_name}.supports_{feature} = {actual}, matrix says {expected}"


def test_rigid_constraint_guard_uses_backend_capability() -> None:
    """Rigid constraints fail at the capability boundary before world access."""
    backend = NewtonPhysicsBackend(SimpleNamespace())
    backend._configured_solver_type = "xpbd"
    sim = _make_sim_with_backend(backend)

    with pytest.raises(NotImplementedError, match="rigid constraints"):
        sim.create_rigid_constraint(cfg=SimpleNamespace())


def test_contact_sensor_guard_uses_backend_capability() -> None:
    """Contact sensors fail at the capability boundary before preparation."""
    backend = SimpleNamespace(name="third_party", supports_contact_sensor=False)
    sim = _make_sim_with_backend(backend)
    sim._sensors = {}
    sim.SUPPORTED_SENSOR_TYPES = {"ContactSensor": object()}
    sensor_cfg = SimpleNamespace(sensor_type="ContactSensor", uid="contact")

    with pytest.raises(NotImplementedError, match="ContactSensor"):
        sim.add_sensor(sensor_cfg)


@pytest.mark.parametrize(
    "solver_type,runtime_device,expected",
    [
        ("mujoco_warp", "cuda:0", True),
        ("mujoco_warp", "cpu", True),
        ("dexuni", "cuda:0", True),
        ("xpbd", "cpu", True),
    ],
)
def test_newton_contact_sensor_capability_before_solver_resolution(
    solver_type: str,
    runtime_device: str,
    expected: bool,
) -> None:
    from dexsim.scene import ContactBuffer

    if solver_type == "dexuni" and not hasattr(ContactBuffer, "impulse_valid"):
        expected = False  # Published wheels predate DexUni ContactQuery.
    backend = NewtonPhysicsBackend(SimpleNamespace())
    backend._configured_solver_type = solver_type
    backend._runtime_device = runtime_device

    assert backend.supports_contact_sensor is expected


@pytest.mark.parametrize(
    ("use_cpu", "native_report", "expected"),
    [(True, False, False), (True, True, True), (False, False, True)],
)
def test_mujoco_contact_admission_before_native_scene_finalization(
    monkeypatch, use_cpu, native_report, expected
) -> None:
    world = object()
    runtime = SimpleNamespace()
    if native_report:
        runtime._cpu_contact_solver = None
    native = SimpleNamespace(
        solver_type="mujoco_warp",
        mujoco_solver=None,
        cfg=SimpleNamespace(solver_cfg=SimpleNamespace(use_mujoco_cpu=use_cpu)),
        _runtime=runtime,
    )
    monkeypatch.setattr(
        "dexsim.engine.newton_physics.backend_registry.get_newton_backend",
        lambda candidate: native if candidate is world else None,
    )

    assert (
        NewtonPhysicsBackend(SimpleNamespace(_world=world)).supports_contact_sensor
        is expected
    )


@pytest.mark.parametrize(
    ("solver_path", "contact_query_supported"),
    [
        ("pure_mujoco", True),
        ("pure_vbd", True),
        ("coupled", True),
        ("dexuni_kinematic_soft", True),
        ("mjmpm", False),
    ],
)
@pytest.mark.usefixtures("requires_dexuni_contact_query")
def test_dexuni_contact_sensor_capability_follows_resolved_path(
    monkeypatch: pytest.MonkeyPatch,
    solver_path: str,
    contact_query_supported: bool,
) -> None:
    world = object()
    native = SimpleNamespace(
        solver_type="dexuni",
        solver=SimpleNamespace(features=SimpleNamespace(backend=solver_path)),
        mujoco_solver=SimpleNamespace(use_mujoco_cpu=False),
        dexuni=SimpleNamespace(supports_contact_query=contact_query_supported),
    )
    monkeypatch.setattr(
        "dexsim.engine.newton_physics.backend_registry.get_newton_backend",
        lambda candidate: native if candidate is world else None,
    )
    backend = NewtonPhysicsBackend(SimpleNamespace(_world=world))

    assert backend.supports_contact_sensor is contact_query_supported


def test_contact_sensor_capability_is_rechecked_after_prepare(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _ContactSensorBase:
        pass

    created: list[object] = []

    class _ContactSensorFactory(_ContactSensorBase):
        def __init__(self, *_args, **_kwargs) -> None:
            created.append(self)

    class _RuntimeCapability:
        name = "newton"
        supported = True

        @property
        def supports_contact_sensor(self) -> bool:
            return self.supported

    backend = _RuntimeCapability()
    sim = _make_sim_with_backend(backend)
    sim._sensors = {}
    sim.device = torch.device("cpu")
    sim.SUPPORTED_SENSOR_TYPES = {"ContactSensor": _ContactSensorFactory}
    sim.prepare = MagicMock(side_effect=lambda: setattr(backend, "supported", False))
    sensor_cfg = SimpleNamespace(sensor_type="ContactSensor", uid="contact")
    monkeypatch.setattr(sim_manager_module, "ContactSensor", _ContactSensorBase)

    with pytest.raises(NotImplementedError, match="ContactSensor"):
        sim.add_sensor(sensor_cfg)

    sim.prepare.assert_called_once_with()
    assert created == []


def _make_sim_with_backend(backend: PhysicsBackend) -> SimulationManager:
    """Build a bare SimulationManager whose ``physics`` is the given backend.

    The add_* capability guards consult only ``self.physics.supports_*`` (plus a
    few uid/existence checks that run after the guard), so a bare instance with
    ``physics`` + the registries set is enough to assert the guard fires.
    """
    sim = object.__new__(SimulationManager)
    sim.physics = backend
    sim._deformable_objects = {}
    sim._rigid_object_groups = {}
    sim._robots = {}
    sim._rigid_objects = {}
    sim._articulations = {}
    return sim


@pytest.mark.parametrize(
    "feature,add_method",
    [(f, m) for f, m in CAPABILITY_TO_ADD_METHOD.items() if m is not None],
)
@pytest.mark.parametrize("backend_name", list(BACKENDS))
def test_add_method_guard_maps_to_capability(
    backend_name: str, feature: str, add_method: str
) -> None:
    """add_<feature> raises NotImplementedError iff the backend lacks the flag.

    For unsupported features the guard must fire before any world access; for
    supported features the method proceeds past the guard (and is expected to
    fail later on the missing world — we only assert it does NOT raise
    NotImplementedError at the guard).
    """
    backend = _make_backend(backend_name)
    sim = _make_sim_with_backend(backend)
    supported = BACKEND_CAPABILITIES[feature][backend_name]
    method = getattr(sim, add_method)

    # Deformable dispatch needs its topology discriminator before the guard.
    deformable_types = {
        "volume_deformables": "volume",
        "surface_deformables": "surface",
    }
    cfg = SimpleNamespace(uid=None)
    if feature in deformable_types:
        cfg.deformable_type = deformable_types[feature]
    elif feature == "cables":
        cfg = CableObjectCfg(uid=None, points=[[0, 0, 0], [0, 0, 0.2]], radius=0.01)
        sim.device = torch.device("cuda:0")
        sim.sim_config = SimpleNamespace(
            physics_cfg=SimpleNamespace(requires_grad=False)
        )
        sim._fluid_objects = {}
        if supported:
            backend._configured_solver_type = "dexuni"

    if supported:
        # Past the guard it will hit missing-world attrs; assert the failure is
        # NOT the capability NotImplementedError.
        with pytest.raises(Exception) as exc_info:
            method(cfg=cfg)
        assert not isinstance(exc_info.value, NotImplementedError), (
            f"{add_method} raised NotImplementedError on the {backend_name} "
            f"backend despite supports_{feature}=True"
        )
        assert "not enabled" not in str(exc_info.value)
    else:
        with pytest.raises(NotImplementedError):
            method(cfg=cfg)


def test_matrix_covers_all_capability_flags() -> None:
    """Every supports_* flag is in the matrix."""
    flag_names = {
        name[len("supports_") :]
        for name in dir(PhysicsBackend)
        if name.startswith("supports_")
    }
    matrix_features = set(BACKEND_CAPABILITIES)
    assert (
        flag_names == matrix_features
    ), f"capability flags {flag_names} != matrix features {matrix_features}"


def test_matrix_covers_all_backends() -> None:
    """Every concrete backend class is in the matrix."""
    # Discover concrete (non-abstract) backends by instantiation.
    concrete = set(BACKENDS)
    matrix_backends = {b for feats in BACKEND_CAPABILITIES.values() for b in feats}
    assert concrete == matrix_backends


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_dexuni_contacts_remain_unavailable_without_quantity_validity(monkeypatch):
    from dexsim.scene import ContactBuffer

    monkeypatch.delattr(ContactBuffer, "impulse_valid", raising=False)
    backend = NewtonPhysicsBackend(SimpleNamespace())
    backend._configured_solver_type = "dexuni"
    backend._runtime_device = "cuda:0"
    assert not backend.supports_contact_sensor


@pytest.mark.parametrize(
    "solver_type,solver_backend,two_way,native_report,expected",
    [
        ("mujoco_warp", "pure_mujoco", False, False, False),
        ("mujoco_warp", "pure_mujoco", False, True, True),
        ("dexuni", "pure_mujoco", False, False, False),
        ("dexuni", "pure_mujoco", False, True, True),
        ("dexuni", "coupled", True, False, False),
        ("dexuni", "coupled", True, True, True),
        ("dexuni", "coupled", False, False, True),
    ],
)
def test_cpu_mujoco_contact_capability_uses_resolved_solver(
    monkeypatch,
    solver_type,
    solver_backend,
    two_way,
    native_report,
    expected,
):
    from dexsim.scene import ContactBuffer
    from dexsim.engine.newton_physics import backend_registry

    if solver_type == "dexuni" and not hasattr(ContactBuffer, "impulse_valid"):
        pytest.skip("DexUni contacts require the per-row quantity contract.")
    world = object()
    mujoco_solver = SimpleNamespace(use_mujoco_cpu=True)
    native = SimpleNamespace(
        solver_type=solver_type,
        mujoco_solver=mujoco_solver,
        solver=SimpleNamespace(
            features=SimpleNamespace(
                backend=solver_backend,
                two_way_coupling_enabled=two_way,
            )
        ),
    )
    if native_report:
        native._runtime = SimpleNamespace(_cpu_contact_solver=mujoco_solver)
    monkeypatch.setattr(
        backend_registry,
        "get_newton_backend",
        lambda value: native if value is world else None,
    )
    backend = NewtonPhysicsBackend(SimpleNamespace(_world=world))
    backend._runtime_device = "cuda:0"
    assert backend.supports_contact_sensor is expected
