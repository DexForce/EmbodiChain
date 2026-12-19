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

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import MISSING
import os
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap
from threading import Event
from types import ModuleType, SimpleNamespace

import pytest
import torch

from embodichain.lab.sim import SimulationManager
from embodichain.lab.sim.sensors import (
    BaseSensor,
    Camera,
    CameraCfg,
    ContactSensorCfg,
    SensorCfg,
    SensorContext,
    SensorRegistration,
    StereoCameraCfg,
    discover_sensor_plugins,
    get_sensor_registration,
    list_sensor_types,
    register_sensor,
)
from embodichain.lab.sim.sensors import registry
from embodichain.utils import configclass
from embodichain.lab.sim.cfg import RenderCfg
from embodichain.lab.sim.shapes import MeshCollisionCfg

pytestmark = pytest.mark.no_sim
REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE_DIR = REPO_ROOT / "examples/sim/sensors/external_joint_encoder"


@configclass
class _Options:
    gain: float = 2.0


class _DecoderMeta(type):
    def from_dict(cls, values):
        return cls(gain=values["gain"])


@configclass
class _MetaOptions(metaclass=_DecoderMeta):
    gain: float = 2.0


@configclass
class _HookedMetaOptions(_MetaOptions):
    @classmethod
    def from_dict_with_defaults(cls, values, defaults):
        pytest.fail("An unowned metaclass decoder must use ordinary decoding")


@configclass
class _MetaProbeCfg(SensorCfg):
    sensor_type: str = "MetaProbe"
    options: _MetaOptions = _MetaOptions()


@configclass
class _HookedMetaProbeCfg(_MetaProbeCfg):
    sensor_type: str = "HookedMetaProbe"
    options: _HookedMetaOptions = _HookedMetaOptions()


@configclass
class _AliasMount(CameraCfg.ExtrinsicsCfg):
    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        if "pos_mm" in values:
            if "pos" in values:
                raise ValueError("pos and pos_mm are mutually exclusive")
            values["pos"] = tuple(
                component / 1000 for component in values.pop("pos_mm")
            )
        return super().from_dict(values)


@configclass
class _OptedAliasMount(_AliasMount):
    @classmethod
    def from_dict_with_defaults(cls, values, defaults):
        cfg = cls.from_dict(values)
        cfg.quat = defaults.quat
        return cfg


@configclass
class _AliasCameraCfg(CameraCfg):
    sensor_type: str = "AliasMountCamera"
    extrinsics: _AliasMount = _AliasMount(quat=(0.0, 0.0, 1.0, 0.0))


@configclass
class _OptedAliasCameraCfg(_AliasCameraCfg):
    sensor_type: str = "OptedAliasMountCamera"
    extrinsics: _OptedAliasMount = _OptedAliasMount(quat=(0.0, 0.0, 1.0, 0.0))


@configclass
class _DecoderProbeCfg(SensorCfg):
    sensor_type: str = "DecoderProbe"
    render: RenderCfg = RenderCfg()
    collision: MeshCollisionCfg = MeshCollisionCfg()


@configclass
class _ProbeCfg(SensorCfg):
    sensor_type: str = "TestProbe"
    options: _Options = _Options()
    offsets: list[_Options] = []
    asset_uid: str = MISSING


@configclass
class _RequiredOptions:
    gain: float = MISSING
    offset: float = 0.0


@configclass
class _RequiredCalibration(SensorCfg.OffsetCfg):
    gain: float = MISSING


@configclass
class _CustomCalibrationProbeCfg(SensorCfg):
    sensor_type: str = "CustomCalibrationProbe"
    calibration: _RequiredCalibration = _RequiredCalibration()


@configclass
class _CalibratedProbeCfg(_ProbeCfg):
    sensor_type: str = "CalibratedTestProbe"
    options: _RequiredOptions = _RequiredOptions(gain=5.0, offset=1.0)


@configclass
class _TypedProbeCfg(SensorCfg):
    sensor_type: str = "TypedTestProbe"
    options: _RequiredOptions = _RequiredOptions()
    required: _RequiredOptions = MISSING
    optional: _RequiredOptions | None = None
    chain: list[_RequiredOptions] = []


class _Probe(BaseSensor):
    def __init__(self, cfg: _ProbeCfg, *, context: SensorContext) -> None:
        super().__init__(cfg, context=context)

    def _build_sensor_from_config(self, cfg: _ProbeCfg, device: torch.device) -> None:
        self._data_buffer["reading"] = torch.full(
            (self.context.num_instances, 1), cfg.options.gain, device=device
        )

    def update(self, **kwargs: object) -> None:
        pass

    def get_arena_pose(self, to_matrix: bool = False) -> None:
        return None

    def get_local_pose(self, to_matrix: bool = False) -> None:
        return None

    def set_local_pose(self, pose: torch.Tensor, env_ids=None) -> None:
        raise NotImplementedError


@pytest.fixture(autouse=True)
def isolated_registry(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(registry, "_registrations", registry._registrations.copy())
    monkeypatch.setattr(registry, "_entry_points", {})
    monkeypatch.setattr(registry, "_discovered", False)
    monkeypatch.setattr(registry, "_loading", {})
    monkeypatch.setattr(registry, "_waiting_on", {}, raising=False)
    monkeypatch.setattr(
        registry, "metadata", SimpleNamespace(entry_points=lambda **kwargs: ())
    )
    yield


def _manager() -> SimulationManager:
    manager = object.__new__(SimulationManager)
    manager.sim_config = SimpleNamespace(num_envs=2)
    manager.device = torch.device("cpu")
    manager._sensors = {}
    manager._lights = {}
    manager._robots = {}
    manager._articulations = {}
    manager._visualization_topology_revision = 0
    manager._visualization_sim_step = 12
    manager._visualization_sim_time = 0.25
    manager.prepare = lambda: None
    return manager


def _registration() -> SensorRegistration:
    return SensorRegistration("TestProbe", _ProbeCfg, _Probe)


def test_explicit_registration_shares_nested_config_decode_and_construction() -> None:
    register_sensor(_registration())
    cfg = SensorCfg.from_dict(
        {
            "sensor_type": "TestProbe",
            "uid": "probe",
            "asset_uid": "robot",
            "options": {"gain": 3.0},
            "offsets": [{"gain": 4.0}],
        }
    )
    assert type(cfg) is _ProbeCfg
    assert cfg.options.gain == 3.0
    assert isinstance(cfg.offsets[0], _Options) and cfg.offsets[0].gain == 4.0
    manager = _manager()
    sensor = manager.add_sensor(cfg)
    torch.testing.assert_close(
        sensor.get_data()["reading"], torch.tensor([[3.0], [3.0]])
    )
    assert sensor.num_instances == 2
    assert sensor.context.clock.physics_step_index == 12
    assert "TestProbe" not in SimulationManager.SUPPORTED_SENSOR_TYPES
    assert type(SensorCfg.from_dict(cfg.to_dict())) is _ProbeCfg


def test_required_plugin_fields_fail_before_scene_preparation() -> None:
    register_sensor(_registration())
    manager = _manager()
    manager.prepare = lambda: pytest.fail("Incomplete config must fail before prepare")
    with pytest.raises(TypeError, match="asset_uid"):
        manager.add_sensor(_ProbeCfg(uid="probe"))
    assert manager._sensors == {}


@pytest.mark.parametrize("optional", [{"gain": 2.0}, None])
def test_nested_required_and_optional_configurations_decode_from_annotations(
    optional: dict | None,
) -> None:
    register_sensor(SensorRegistration("TypedTestProbe", _TypedProbeCfg, _Probe))
    cfg = SensorCfg.from_dict(
        {
            "sensor_type": "TypedTestProbe",
            "options": {"gain": 1.0},
            "required": {"gain": 3.0},
            "optional": optional,
            "chain": [{"gain": 4.0}],
        }
    )
    cfg.validate()
    assert isinstance(cfg.options, _RequiredOptions) and cfg.options.gain == 1.0
    assert isinstance(cfg.required, _RequiredOptions) and cfg.required.gain == 3.0
    assert isinstance(cfg.chain[0], _RequiredOptions) and cfg.chain[0].gain == 4.0
    if optional is None:
        assert cfg.optional is None
    else:
        assert isinstance(cfg.optional, _RequiredOptions) and cfg.optional.gain == 2.0
    assert SensorCfg.from_dict(cfg.to_dict()).to_dict() == cfg.to_dict()


@pytest.mark.parametrize("callable_factory", [False, True])
def test_registered_camera_is_recognized_before_creating_the_world(
    callable_factory: bool,
) -> None:
    from embodichain.lab.gym.envs import EmbodiedEnv, EmbodiedEnvCfg
    from embodichain.lab.sim.sensors import Camera

    @configclass
    class ExternalCameraCfg(CameraCfg):
        sensor_type: str = "ExternalCamera"

    class ExternalCamera(Camera):
        pass

    def create_camera(cfg, *, context):
        pytest.fail("Renderer prediction must not construct the sensor")

    register_sensor(
        SensorRegistration(
            "ExternalCamera",
            ExternalCameraCfg,
            create_camera if callable_factory else ExternalCamera,
            legacy_factory=not callable_factory,
        )
    )
    env = object.__new__(EmbodiedEnv)
    env.cfg = EmbodiedEnvCfg(sensor=[ExternalCameraCfg(uid="external_camera")])
    env.sim_cfg = env.cfg.sim_cfg
    env.sim_cfg.headless = True
    assert env._requires_native_renderer()
    assert "ExternalCamera" not in SimulationManager.SUPPORTED_SENSOR_TYPES


@pytest.mark.parametrize("overrides,offset", [({}, 1.0), ({"offset": 9.0}, 9.0)])
def test_partial_nested_overrides_preserve_owned_calibration_defaults(
    overrides: dict,
    offset: float,
) -> None:
    register_sensor(
        SensorRegistration("CalibratedTestProbe", _CalibratedProbeCfg, _Probe)
    )
    cfg = SensorCfg.from_dict(
        {
            "sensor_type": "CalibratedTestProbe",
            "asset_uid": "robot",
            "options": overrides,
        }
    )
    cfg.validate()
    assert cfg.options.gain == 5.0
    assert cfg.options.offset == offset
    assert _CalibratedProbeCfg().options.offset == 1.0


@pytest.mark.parametrize("redeclare", [False, True])
def test_inherited_annotations_use_their_declaring_module(
    monkeypatch: pytest.MonkeyPatch,
    redeclare: bool,
) -> None:
    base = ModuleType("sensor_test_base")
    plugin = ModuleType("sensor_test_plugin")
    monkeypatch.setitem(sys.modules, base.__name__, base)
    monkeypatch.setitem(sys.modules, plugin.__name__, plugin)
    exec(
        textwrap.dedent("""
        from __future__ import annotations
        from embodichain.utils import configclass
        from embodichain.lab.sim.sensors import SensorCfg
        @configclass
        class Calibration:
            gain: float = 1.0
        @configclass
        class BaseCfg(SensorCfg):
            calibration: Calibration | None = None
    """),
        base.__dict__,
    )
    exec(
        textwrap.dedent("""
        from __future__ import annotations
        from embodichain.utils import configclass
        from sensor_test_base import BaseCfg
        @configclass
        class Calibration:
            offset: float = 2.0
        @configclass
        class PluginCfg(BaseCfg):
            sensor_type: str = "InheritedModuleProbe"
    """) + ("    calibration: Calibration | None = None\n" if redeclare else ""),
        plugin.__dict__,
    )
    register_sensor(
        SensorRegistration("InheritedModuleProbe", plugin.PluginCfg, _Probe)
    )
    field, expected_type = (
        ("offset", plugin.Calibration) if redeclare else ("gain", base.Calibration)
    )
    cfg = SensorCfg.from_dict(
        {"sensor_type": "InheritedModuleProbe", "calibration": {field: 5.0}}
    )
    cfg.validate()
    assert type(cfg.calibration) is expected_type
    assert getattr(cfg.calibration, field) == 5.0


def test_camera_custom_decoder_preserves_calibration_defaults() -> None:
    @configclass
    class CalibratedCameraCfg(CameraCfg):
        sensor_type: str = "CalibratedCamera"
        extrinsics: CameraCfg.ExtrinsicsCfg = CameraCfg.ExtrinsicsCfg(
            pos=(1.0, 2.0, 3.0), quat=(0.0, 0.0, 1.0, 0.0)
        )

    register_sensor(SensorRegistration("CalibratedCamera", CalibratedCameraCfg, _Probe))
    cfg = SensorCfg.from_dict(
        {"sensor_type": "CalibratedCamera", "extrinsics": {"parent": "arm/tool"}}
    )
    assert cfg.extrinsics.pos == (1.0, 2.0, 3.0)
    assert cfg.extrinsics.quat == (0.0, 0.0, 1.0, 0.0)
    assert cfg.extrinsics.parent == "arm/tool"
    assert CalibratedCameraCfg().extrinsics.parent is None


def test_custom_decoders_receive_only_authored_keys() -> None:
    register_sensor(SensorRegistration("DecoderProbe", _DecoderProbeCfg, _Probe))
    cfg = SensorCfg.from_dict(
        {
            "sensor_type": "DecoderProbe",
            "render": {"preset": "gaussian"},
            "collision": {"sdf_max_resolution": 32},
        }
    )
    assert cfg.render.gaussian.enabled
    assert cfg.collision.sdf_resolution == 32


@pytest.mark.parametrize("cfg_type", [_MetaProbeCfg, _HookedMetaProbeCfg])
def test_metaclass_decoder_falls_back_to_ordinary_authored_input(cfg_type):
    name = cfg_type().sensor_type
    register_sensor(SensorRegistration(name, cfg_type, _Probe))
    cfg = SensorCfg.from_dict({"sensor_type": name, "options": {"gain": 7.0}})
    assert cfg.options.gain == 7.0
    assert type(cfg.options) is type(cfg_type().options)


@pytest.mark.parametrize("cfg_type", [_AliasCameraCfg, _OptedAliasCameraCfg])
def test_overridden_mount_decoder_requires_explicit_defaults_opt_in(cfg_type):
    name = cfg_type().sensor_type
    register_sensor(SensorRegistration(name, cfg_type, _Probe))
    cfg = SensorCfg.from_dict(
        {"sensor_type": name, "extrinsics": {"pos_mm": [1000, 2000, 3000]}}
    )
    assert cfg.extrinsics.pos == (1.0, 2.0, 3.0)
    assert cfg.extrinsics.quat == (
        (0.0, 0.0, 1.0, 0.0)
        if cfg_type is _OptedAliasCameraCfg
        else (0.0, 0.0, 0.0, 1.0)
    )


@pytest.mark.parametrize("gain", [None, 5.0])
def test_custom_decoder_does_not_serialize_missing_defaults_as_supplied_values(
    gain: float | None,
) -> None:
    register_sensor(
        SensorRegistration("CustomCalibrationProbe", _CustomCalibrationProbeCfg, _Probe)
    )
    values = {"parent": "arm/tool"}
    if gain is not None:
        values["gain"] = gain
    cfg = SensorCfg.from_dict(
        {"sensor_type": "CustomCalibrationProbe", "calibration": values}
    )
    if gain is None:
        assert cfg.calibration.gain is MISSING
        with pytest.raises(TypeError, match="calibration.gain"):
            cfg.validate()
    else:
        cfg.validate()
        assert cfg.calibration.gain == 5.0


@pytest.mark.parametrize("sensor_type", ["Camera", "StereoCamera"])
def test_non_nullable_nested_configuration_rejects_null(sensor_type: str) -> None:
    with pytest.raises(ValueError, match="extrinsics.*null"):
        SensorCfg.from_dict({"sensor_type": sensor_type, "extrinsics": None})


@pytest.mark.parametrize("invalid", [42, [], "invalid"])
def test_nested_configuration_rejects_non_mapping_values(invalid: object) -> None:
    with pytest.raises(ValueError, match="extrinsics.*ExtrinsicsCfg.*mapping"):
        SensorCfg.from_dict({"sensor_type": "Camera", "extrinsics": invalid})


def test_nested_configuration_preserves_constructed_configuration() -> None:
    extrinsics = CameraCfg.ExtrinsicsCfg(parent="arm/tool", pos=(1.0, 2.0, 3.0))
    cfg = SensorCfg.from_dict({"sensor_type": "Camera", "extrinsics": extrinsics})
    cfg.validate()
    assert cfg.extrinsics is extrinsics


def test_constructed_configuration_accepts_declared_type_with_specialized_default() -> (
    None
):
    @configclass
    class SpecializedOptions(_Options):
        calibration: float = 3.0

    @configclass
    class ConstructedProbeCfg(_ProbeCfg):
        sensor_type: str = "ConstructedProbe"
        options: _Options = SpecializedOptions()

    register_sensor(SensorRegistration("ConstructedProbe", ConstructedProbeCfg, _Probe))
    options = _Options(gain=7.0)
    cfg = SensorCfg.from_dict({"sensor_type": "ConstructedProbe", "options": options})
    assert cfg.options is options


def test_duplicate_registration_and_api_mismatch_are_explicit() -> None:
    register_sensor(_registration())
    with pytest.raises(ValueError, match="already registered"):
        register_sensor(_registration())
    with pytest.raises(ValueError, match="supports API 1"):
        register_sensor(
            SensorRegistration("TestProbe", _ProbeCfg, _Probe, api_version=2)
        )


def test_installed_names_are_discovered_without_loading_plugins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []
    entry = SimpleNamespace(
        name="TestProbe",
        value="external.sensor:REGISTRATION",
        load=lambda: calls.append("load") or _registration(),
    )
    monkeypatch.setattr(registry.metadata, "entry_points", lambda **kwargs: [entry])
    discover_sensor_plugins()
    discovered = list_sensor_types()
    assert discovered == sorted(set(discovered))
    assert {"Camera", "ContactSensor", "StereoCamera", "TestProbe"} <= set(discovered)
    assert calls == []
    SensorCfg.from_dict({"sensor_type": "Camera"})
    assert calls == []
    assert get_sensor_registration("TestProbe").config_cls is _ProbeCfg
    get_sensor_registration("TestProbe")
    assert calls == ["load"]


@pytest.mark.parametrize("duplicate_name", ["Camera", "TestProbe"])
def test_discovery_rejects_collisions_without_partial_registration(
    monkeypatch: pytest.MonkeyPatch, duplicate_name: str
) -> None:
    entries = [
        SimpleNamespace(name=duplicate_name, value="package_a:REGISTRATION"),
        SimpleNamespace(name=duplicate_name, value="package_b:REGISTRATION"),
    ]
    monkeypatch.setattr(registry.metadata, "entry_points", lambda **kwargs: entries)
    with pytest.raises(ValueError, match=f"Duplicate sensor type '{duplicate_name}'"):
        discover_sensor_plugins()
    assert not registry._entry_points


def test_plugin_load_failure_identifies_entry_point_and_preserves_cause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def load():
        raise ImportError("missing optional sensor SDK")

    entry = SimpleNamespace(
        name="TestProbe", value="external.sensor:REGISTRATION", load=load
    )
    monkeypatch.setattr(registry.metadata, "entry_points", lambda **kwargs: [entry])
    with pytest.raises(RuntimeError, match="external.sensor:REGISTRATION") as caught:
        get_sensor_registration("TestProbe")
    assert isinstance(caught.value.__cause__, ImportError)
    assert "TestProbe" not in registry._registrations


@pytest.mark.parametrize("fail", [False, True])
def test_concurrent_plugin_resolution_shares_one_load(
    monkeypatch: pytest.MonkeyPatch,
    fail: bool,
) -> None:
    entered, release, joined = Event(), Event(), Event()
    calls = []
    expected = _registration()

    def load():
        calls.append("load")
        entered.set()
        assert release.wait(5), "Concurrent caller never joined"
        if fail:
            raise ImportError("optional SDK missing")
        return expected

    class ObservedFuture(registry.Future):
        def result(self, timeout=None):
            joined.set()
            return super().result(timeout)

    monkeypatch.setattr(registry, "Future", ObservedFuture)
    entry = SimpleNamespace(name="TestProbe", value="external:REGISTRATION", load=load)
    monkeypatch.setattr(registry.metadata, "entry_points", lambda **kwargs: [entry])
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(get_sensor_registration, "TestProbe")
        assert entered.wait(5)
        second = pool.submit(get_sensor_registration, "TestProbe")
        try:
            assert joined.wait(5), "Concurrent caller did not wait for the first load"
        finally:
            release.set()
        if fail:
            errors = []
            for future in (first, second):
                with pytest.raises(
                    RuntimeError, match="optional SDK missing"
                ) as caught:
                    future.result(timeout=5)
                errors.append(caught.value)
            assert errors[0] is errors[1]
        else:
            assert first.result(timeout=5) is second.result(timeout=5) is expected
    assert calls == ["load"]


def test_recursive_plugin_import_reports_error_and_allows_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry = SimpleNamespace(
        name="TestProbe",
        value="external:REGISTRATION",
        load=lambda: get_sensor_registration("TestProbe"),
    )
    monkeypatch.setattr(registry.metadata, "entry_points", lambda **kwargs: [entry])
    with pytest.raises(RuntimeError, match="Recursive loading"):
        get_sensor_registration("TestProbe")
    entry.load = _registration
    assert get_sensor_registration("TestProbe").config_cls is _ProbeCfg


def test_concurrent_plugin_dependency_cycle_fails_without_hanging(
    tmp_path: Path,
) -> None:
    """Bound the cycle and retry separately from native imports and teardown."""
    script = textwrap.dedent("""
        import faulthandler
        from threading import Barrier, Thread
        from types import SimpleNamespace
        from embodichain.lab.sim.sensors import SensorCfg, SensorRegistration, get_sensor_registration
        from embodichain.lab.sim.sensors import registry
        from embodichain.utils import configclass

        @configclass
        class FirstCfg(SensorCfg):
            sensor_type: str = 'FirstCycleSensor'

        @configclass
        class SecondCfg(SensorCfg):
            sensor_type: str = 'SecondCycleSensor'

        # Start after importing the simulation stack. Include the retry so a
        # leaked pending registration also produces the blocked thread stacks.
        faulthandler.dump_traceback_later(15, exit=True)
        ready = Barrier(2)
        errors = []

        def load(other):
            ready.wait(timeout=5)
            get_sensor_registration(other)

        entries = [
            SimpleNamespace(name='FirstCycleSensor', value='first:SENSOR', load=lambda: load('SecondCycleSensor')),
            SimpleNamespace(name='SecondCycleSensor', value='second:SENSOR', load=lambda: load('FirstCycleSensor')),
        ]
        registry.metadata = SimpleNamespace(entry_points=lambda **kwargs: entries)

        def resolve(name):
            try:
                get_sensor_registration(name)
            except RuntimeError as error:
                errors.append(error)

        threads = [Thread(target=resolve, args=(entry.name,), daemon=True) for entry in entries]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)
        assert not any(thread.is_alive() for thread in threads), 'Cyclic plugin dependencies deadlocked'
        assert len(errors) == 2
        assert all('Cyclic loading' in str(error) for error in errors), errors
        # A failed cycle must leave registrations retryable with corrected loaders.
        expected = [SensorRegistration('FirstCycleSensor', FirstCfg, lambda cfg, **kwargs: None),
                    SensorRegistration('SecondCycleSensor', SecondCfg, lambda cfg, **kwargs: None)]
        for entry, registration in zip(entries, expected):
            entry.load = lambda registration=registration: registration
            assert get_sensor_registration(entry.name) is registration
        faulthandler.cancel_dump_traceback_later()
    """)
    environment = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        # The outer bound also covers interpreter startup and native shutdown
        # while other workers import the same libraries.
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_legacy_override_does_not_import_installed_plugin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_load():
        pytest.fail("Legacy override must not import the installed plugin")

    entry = SimpleNamespace(
        name="TestProbe", value="external:REGISTRATION", load=fail_load
    )
    monkeypatch.setattr(registry.metadata, "entry_points", lambda **kwargs: [entry])
    manager = _manager()
    manager.SUPPORTED_SENSOR_TYPES = {
        "TestProbe": lambda cfg, device: _Probe(
            cfg, context=SensorContext.from_manager(manager)
        )
    }
    sensor = manager.add_sensor(_ProbeCfg(uid="legacy", asset_uid="robot"))
    torch.testing.assert_close(sensor.get_data()["reading"], torch.full((2, 1), 2.0))


def test_unknown_type_has_the_same_installation_guidance_in_config_and_manager() -> (
    None
):
    with pytest.raises(ValueError, match="Install its package"):
        SensorCfg.from_dict({"sensor_type": "NotInstalled"})
    with pytest.raises(ValueError, match="Unsupported sensor type 'NotInstalled'"):
        _manager().add_sensor(SensorCfg(uid="missing", sensor_type="NotInstalled"))


@pytest.mark.parametrize(
    ("sensor_type", "cfg_type", "extra"),
    [
        ("Camera", CameraCfg, {"extrinsics": {"parent": "robot/wrist"}}),
        ("StereoCamera", StereoCameraCfg, {"enable_disparity": True}),
        (
            "ContactSensor",
            ContactSensorCfg,
            {
                "articulation_cfg_list": [
                    {"articulation_uid": "robot", "link_name_list": ["foot"]}
                ]
            },
        ),
    ],
)
def test_builtin_configurations_keep_nested_values_and_round_trip(
    sensor_type: str, cfg_type: type[SensorCfg], extra: dict
) -> None:
    cfg = SensorCfg.from_dict({"sensor_type": sensor_type, "uid": "sensor", **extra})
    assert type(cfg) is cfg_type
    assert SensorCfg.from_dict(cfg.to_dict()).to_dict() == cfg.to_dict()
    if sensor_type == "Camera":
        assert cfg.extrinsics.parent == "robot/wrist"
    elif sensor_type == "StereoCamera":
        assert cfg.enable_disparity
    else:
        assert cfg.articulation_cfg_list[0].link_name_list == ["foot"]


def test_explicit_legacy_factory_keeps_two_argument_calling_convention() -> None:
    manager = _manager()

    def legacy(cfg, device):
        assert device == torch.device("cpu")
        return _Probe(cfg, context=SensorContext.from_manager(manager))

    register_sensor(
        SensorRegistration("TestProbe", _ProbeCfg, legacy, legacy_factory=True)
    )
    sensor = manager.add_sensor(_ProbeCfg(uid="legacy", asset_uid="robot"))
    assert sensor.device == torch.device("cpu") and sensor.num_instances == 2


@pytest.mark.parametrize("physical_registry", ["_robots", "_articulations"])
def test_context_clock_and_owned_state_follow_only_the_selected_manager(
    physical_registry: str,
) -> None:
    manager = _manager()
    # Distinct state rows make accidental environment broadcasting visible.
    qpos = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    qvel = torch.tensor([[0.1, 0.2], [0.3, 0.4]])
    getattr(manager, physical_registry)["robot"] = SimpleNamespace(
        get_qpos=lambda: qpos, get_qvel=lambda: qvel
    )
    # Physical and sensor UIDs intentionally occupy separate namespaces.
    manager._sensors["robot"] = object()
    context = SensorContext.from_manager(manager)
    snapshot = context.state.get_joint_state("robot")
    assert context.clock.now() == 0.25
    manager._visualization_sim_step = 13
    assert context.clock.physics_step_index == 13
    qpos[0, 0] = 99.0
    torch.testing.assert_close(snapshot["qpos"], torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    snapshot["qvel"].zero_()
    assert qvel[0, 0] == pytest.approx(0.1)
    with pytest.raises(ValueError, match="does not provide joint state"):
        context.state.get_joint_state("missing")
    manager._is_pending_kill = True
    with pytest.raises(RuntimeError, match="unavailable"):
        context.clock.now()


@pytest.mark.slow
def test_wheel_installed_external_sensor_supports_python_yaml_and_manager(
    tmp_path: Path,
) -> None:
    """Exercise actual distribution metadata, rather than adding example source to sys.path."""
    source = tmp_path / "source"
    shutil.copytree(EXAMPLE_DIR, source)
    wheels = tmp_path / "wheels"
    target = tmp_path / "installed"

    def run(args: list[str], **kwargs) -> None:
        result = subprocess.run(args, capture_output=True, text=True, **kwargs)
        assert result.returncode == 0, result.stdout + result.stderr

    run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-build-isolation",
            "--no-deps",
            "--no-index",
            "--wheel-dir",
            str(wheels),
            str(source),
        ]
    )
    wheel = next(wheels.glob("*.whl"))
    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--no-index",
            "--no-compile",
            "--target",
            str(target),
            str(wheel),
        ]
    )
    script = textwrap.dedent("""
        from types import SimpleNamespace
        import torch
        import yaml
        from embodichain.lab.sim import SimulationManager
        from embodichain.lab.sim.sensors import SensorCfg, list_sensor_types
        from embodichain.lab.gym.utils.gym_utils import config_to_cfg

        assert "ExampleJointEncoder" in list_sensor_types()
        values = yaml.safe_load("sensor_type: ExampleJointEncoder\\nuid: robot\\nasset_uid: robot")
        cfg = SensorCfg.from_dict(values)
        from embodichain_joint_encoder_example import JointEncoderCfg
        assert isinstance(cfg, JointEncoderCfg)
        env_cfg = config_to_cfg({"id": "EmbodiedEnv-v1", "physics": "default", "env": {}, "robot": {}, "sensor": [values]})
        assert isinstance(env_cfg.sensor[0], JointEncoderCfg)

        sim = object.__new__(SimulationManager)
        sim.sim_config = SimpleNamespace(num_envs=3)
        sim.device = torch.device("cpu")
        sim._sensors = {}
        sim._lights = {}
        sim._articulations = {}
        sim._visualization_topology_revision = 0
        sim.prepare = lambda: None
        position = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        velocity = torch.tensor([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
        sim._robots = {"robot": SimpleNamespace(get_qpos=lambda: position, get_qvel=lambda: velocity)}
        sensor = sim.add_sensor(cfg)
        torch.testing.assert_close(sensor.get_data()["qpos"], position)
        torch.testing.assert_close(sensor.get_data()["qvel"], velocity)
        selections = (
            ([0], [[0.0, 0.0], [3.0, 4.0], [5.0, 6.0]]),
            (torch.tensor([2, 0], dtype=torch.int32), [[0.0, 0.0], [3.0, 4.0], [0.0, 0.0]]),
            (torch.arange(3), [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]),
            (torch.tensor([], dtype=torch.long), [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        )
        for rows, expected in selections:
            sensor.update(fetch_only=True)
            torch.testing.assert_close(sensor.get_data()["qpos"], position)
            sensor.reset(rows)
            torch.testing.assert_close(sensor.get_data()["qpos"], torch.tensor(expected))
            torch.testing.assert_close(position, torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))
        other = sim.add_sensor(JointEncoderCfg(uid="python_encoder", asset_uid="robot"))
        torch.testing.assert_close(other.get_data()["qvel"], velocity)
    """)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(target), str(REPO_ROOT))))
    run([sys.executable, "-c", script], env=env, cwd=tmp_path)


def test_managed_sensor_mount_rebind_and_failed_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = []

    class MountedProbe(_Probe):
        def on_bind(self) -> None:
            events.append("bind")
            assert self.get_mount_pose().shape == (2, 4, 4)
            if self.cfg.options.gain < 0:
                raise RuntimeError("bind failed")

        def on_unbind(self) -> None:
            events.append("unbind")

        def destroy(self) -> None:
            events.append("destroy")

    register_sensor(SensorRegistration("TestProbe", _ProbeCfg, MountedProbe))
    manager = _manager()
    manager._rigid_objects = {}
    parent = torch.eye(4).expand(2, -1, -1).clone()
    parent[1, 0, 3] = 4.0
    manager._robots["robot"] = SimpleNamespace(
        link_names=["tip"],
        num_instances=2,
        get_link_pose=lambda name, to_matrix: parent,
    )
    cfg = _ProbeCfg(
        uid="probe",
        asset_uid="robot",
        options=_Options(gain=-1.0),
        mount=SensorCfg.OffsetCfg(parent="robot/tip", pos=(0.0, 1.0, 0.0)),
    )
    with pytest.raises(RuntimeError, match="bind failed"):
        manager.add_sensor(cfg)
    assert manager._sensors == {}
    assert events == ["bind", "unbind", "destroy"]

    cfg.options.gain = 1.0
    sensor = manager.add_sensor(cfg)
    torch.testing.assert_close(
        sensor.get_mount_pose()[:, :3, 3],
        torch.tensor([[0.0, 1.0, 0.0], [4.0, 1.0, 0.0]]),
    )
    manager._bind_sensor(sensor, 1)
    manager._bind_sensor(sensor, 1)
    manager.remove_asset(sensor.uid)
    assert events == [
        "bind",
        "unbind",
        "destroy",
        "bind",
        "unbind",
        "bind",
        "unbind",
        "destroy",
    ]
    with pytest.raises(RuntimeError, match="no live mount"):
        sensor.get_mount_pose()


def test_scheduled_samples_are_cached_and_reset_rows_are_invalid() -> None:
    acquired = []
    fail = False

    class ScheduledProbe(_Probe):
        def update(self, **kwargs: object) -> None:
            acquired.append(kwargs["sample_dt"])
            self._data_buffer["reading"].fill_(len(acquired))
            if fail:
                raise RuntimeError("acquisition failed after writing")

    register_sensor(SensorRegistration("TestProbe", _ProbeCfg, ScheduledProbe))
    manager = _manager()
    sensor = manager.add_sensor(
        _ProbeCfg(
            uid="probe", asset_uid="robot", sample_phase="physics", sample_period=0.1
        )
    )
    manager._sample_managed_sensors("physics", 12, 0.04)
    manager._sample_managed_sensors("physics", 12, 0.04)
    manager._visualization_sim_time = 0.33
    manager._visualization_sim_step = 14
    manager._sample_managed_sensors("physics", 14, 0.04)
    assert acquired == [0.04]
    assert sensor.get_sample_metadata()["sample_id"].tolist() == [1, 1]
    sensor._invalidate_samples([0])
    assert sensor.get_sample_metadata()["valid"].tolist() == [False, True]
    manager._visualization_sim_time = 0.37
    manager._visualization_sim_step = 15
    manager._sample_managed_sensors("physics", 15, 0.04)
    assert acquired == pytest.approx([0.04, 0.12])
    assert sensor.get_sample_metadata()["physics_step"].tolist() == [15, 15]
    assert sensor.get_sample_metadata()["valid"].tolist() == [True, True]
    last_sample = sensor.get_sample_metadata().clone()
    fail = True
    manager._visualization_sim_time = 0.50
    manager._visualization_sim_step = 16
    with pytest.raises(RuntimeError, match="acquisition failed after writing"):
        manager._sample_managed_sensors("physics", 16, 0.04)
    assert sensor.get_data()["reading"].eq(3).all()
    assert not sensor.get_sample_metadata()["valid"].any()
    for key in ("sample_id", "physics_step", "time"):
        torch.testing.assert_close(sensor.get_sample_metadata()[key], last_sample[key])

    fail = False
    manager._sample_managed_sensors("physics", 16, 0.04)
    assert acquired[-2:] == pytest.approx([0.13, 0.13])
    assert sensor.get_sample_metadata()["sample_id"].tolist() == [3, 3]
    assert sensor.get_sample_metadata()["physics_step"].tolist() == [16, 16]
    assert sensor.get_sample_metadata()["valid"].all()


def test_render_sampling_advances_only_cameras_with_rendered_groups() -> None:
    frames = {3: 0, 5: 0}

    @configclass
    class RenderProbeCfg(CameraCfg):
        sensor_type: str = "RenderProbe"
        render_group: int = MISSING

    class RenderProbe(Camera):
        def __init__(self, cfg: RenderProbeCfg, *, context: SensorContext) -> None:
            BaseSensor.__init__(self, cfg, context=context)

        @property
        def group_ids(self) -> tuple[int, ...]:
            return (self.cfg.render_group,)

        def _build_sensor_from_config(
            self, config: RenderProbeCfg, device: torch.device
        ) -> None:
            self._data_buffer["frame"] = torch.zeros(self.num_instances, device=device)

        def _snapshot_render_metadata(self) -> None:
            pass

        def update(self, **kwargs: object) -> None:
            assert kwargs["fetch_only"] is True
            self._data_buffer["frame"].fill_(frames[self.cfg.render_group])

    def render(groups: list[int]) -> None:
        for group in groups:
            frames[group] += 1

    register_sensor(SensorRegistration("RenderProbe", RenderProbeCfg, RenderProbe))
    manager = _manager()
    manager._require_native_renderer = lambda operation: None
    manager._ensure_render_state = lambda: None
    manager._log_scene_summary = lambda: None
    manager._world = SimpleNamespace(render_camera_group=render)
    left = manager.add_sensor(
        RenderProbeCfg(uid="left", render_group=3, sample_phase="render")
    )
    right = manager.add_sensor(
        RenderProbeCfg(uid="right", render_group=5, sample_phase="render")
    )

    manager.render_camera_group([3])
    assert left.get_sample_metadata()["valid"].all()
    assert left.get_data()["frame"].eq(1).all()
    assert not right.get_sample_metadata()["valid"].any()
    assert right.get_sample_metadata()["sample_id"].eq(0).all()

    first_left = left.get_sample_metadata().clone()
    manager._visualization_sim_time += 0.1
    manager.render_camera_group([5])
    assert right.get_sample_metadata()["valid"].all()
    assert right.get_sample_metadata()["sample_id"].eq(1).all()
    assert right.get_data()["frame"].eq(1).all()
    for key, value in first_left.items():
        torch.testing.assert_close(left.get_sample_metadata()[key], value)


def test_state_reference_sensors_reorder_joints_and_compose_frames() -> None:
    from embodichain.lab.sim.sensors import (
        FrameTransformCfg,
        JointEncoderCfg,
        SensorCfg,
    )

    manager = _manager()
    manager._robots["arm"] = SimpleNamespace(
        joint_names=["a", "b"],
        get_qpos=lambda: torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        get_qvel=lambda: torch.tensor([[5.0, 6.0], [7.0, 8.0]]),
        link_names=["tip"],
        body_state=torch.tensor(
            [[[2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, *([0.0] * 6)]]]
        ).expand(2, -1, -1),
    )
    encoder = manager.add_sensor(
        SensorCfg.from_dict(
            {
                "uid": "enc",
                "sensor_type": "JointEncoder",
                "asset_uid": "arm",
                "joint_names": ["b", "a"],
            }
        )
    )
    transform = manager.add_sensor(
        FrameTransformCfg(
            uid="frame",
            target_uid="arm",
            target_link="tip",
            source_offset=SensorCfg.OffsetCfg(pos=(1.0, 0.0, 0.0)),
            target_offset=SensorCfg.OffsetCfg(pos=(0.0, 1.0, 0.0)),
        )
    )
    manager._sample_managed_sensors("physics", 12, 0.1)
    torch.testing.assert_close(
        encoder.get_data()["qpos"], torch.tensor([[2.0, 1.0], [4.0, 3.0]])
    )
    torch.testing.assert_close(
        transform.get_data()["transform"][:, :3, 3],
        torch.tensor([[1.0, 4.0, 0.0]]).expand(2, -1),
    )


def test_imu_distinguishes_freefall_from_rest_and_partial_reset() -> None:
    from embodichain.lab.sim.sensors import IMUCfg

    manager = _manager()
    manager.sim_config.physics_cfg = SimpleNamespace(gravity=(0.0, 0.0, -9.81))
    body_state = torch.tensor([[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, *([0.0] * 6)]]] * 2)
    manager._robots["arm"] = SimpleNamespace(link_names=["tip"], body_state=body_state)
    with pytest.raises(NotImplementedError, match="Native acceleration"):
        manager.add_sensor(
            IMUCfg(
                uid="strict",
                asset_uid="arm",
                link_name="tip",
                acceleration_source="native",
            )
        )
    sensor = manager.add_sensor(
        IMUCfg(uid="imu", asset_uid="arm", link_name="tip", acceleration_source="auto")
    )
    assert (
        sensor.get_data_descriptors()["acceleration_valid"]["source"]
        == "finite_difference"
    )
    manager._sample_managed_sensors("physics", 12, 0.1)
    assert not sensor.get_data()["acceleration_valid"].any()
    body_state[1, 0, 9] = -0.981
    manager._visualization_sim_time += 0.1
    manager._sample_managed_sensors("physics", 13, 0.1)
    torch.testing.assert_close(
        sensor.get_data()["specific_force"],
        torch.tensor([[0.0, 0.0, 9.81], [0.0, 0.0, 0.0]]),
    )
    sensor.reset([0])
    body_state[1, 0, 9] = -1.962
    manager._visualization_sim_time += 0.1
    manager._sample_managed_sensors("physics", 14, 0.1)
    assert sensor.get_data()["acceleration_valid"].tolist() == [False, True]


@pytest.mark.parametrize("backend", ["default", "newton"])
@pytest.mark.parametrize("frame", ["link", "root", "rigid"])
def test_inertial_difference_uses_velocity_at_sensor_point(
    frame: str, backend: str
) -> None:
    from embodichain.lab.sim.sensors import IMUCfg, PVACfg

    manager = _manager()
    manager.physics = SimpleNamespace(name=backend)
    manager.sim_config.physics_cfg = SimpleNamespace(gravity=(0.0, 0.0, 0.0))
    omega = torch.pi / 2
    body_state = torch.zeros((2, 13))
    body_state[:, 0] = -1.0
    body_state[:, 6] = 1.0
    body_state[:, 12] = omega
    com_pose = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]).expand(2, -1)
    link_name = None
    if frame == "rigid":
        manager._rigid_objects = {
            "body": SimpleNamespace(
                body_state=body_state, body_data=SimpleNamespace(com_pose=com_pose)
            )
        }
    else:

        class Robot:
            link_names = ("other", "tip")
            root_link_name = "tip"

            @property
            def root_state(self) -> torch.Tensor:
                return self.body_state[:, 1]

        robot = Robot()
        robot.body_state = torch.stack(
            (torch.zeros_like(body_state), body_state), dim=1
        )
        link_com_poses = torch.stack((torch.zeros_like(com_pose), com_pose), dim=1)
        if backend == "newton":
            from embodichain.lab.sim.objects.articulation import ArticulationData

            def fetch_link_physical_properties(mass, inertia, poses):
                poses.copy_(link_com_poses)

            data = object.__new__(ArticulationData)
            data.articulation_view = SimpleNamespace(
                is_newton_backend=True,
                fetch_link_physical_properties=fetch_link_physical_properties,
            )
            data._mass = torch.zeros((2, 2))
            data._inertia = torch.zeros((2, 2, 3))
            data._com_pose = torch.empty_like(link_com_poses)
            robot.body_data = data
        else:
            robot.body_data = SimpleNamespace(
                _read_link_com_position=lambda index: link_com_poses[:, index, :3]
            )
        manager._robots["body"] = robot
        body_state = robot.body_state[:, 1]
        if frame == "link":
            link_name = "tip"

    pva = manager.add_sensor(PVACfg(uid="pva", asset_uid="body", link_name=link_name))
    imu = manager.add_sensor(IMUCfg(uid="imu", asset_uid="body", link_name=link_name))
    manager._sample_managed_sensors("physics", 12, 1.0)
    torch.testing.assert_close(
        pva.get_data()["linear_velocity"],
        torch.tensor([[0.0, -omega, 0.0]]).expand(2, -1),
    )
    assert not imu.get_data()["acceleration_valid"].any()

    # The body turns about a stationary COM, so the body origin travels in an arc.
    body_state[:, :3] = torch.tensor([0.0, -1.0, 0.0])
    body_state[:, 5:7] = 2**-0.5
    manager._visualization_sim_time += 1.0
    manager._visualization_sim_step = 13
    manager._sample_managed_sensors("physics", 13, 1.0)
    assert pva.get_data()["acceleration_valid"].all()
    assert imu.get_data()["acceleration_valid"].all()
    torch.testing.assert_close(
        pva.get_data()["linear_velocity"],
        torch.tensor([[omega, 0.0, 0.0]]).expand(2, -1),
    )
    torch.testing.assert_close(
        pva.get_data()["linear_acceleration"],
        torch.tensor([[omega, omega, 0.0]]).expand(2, -1),
    )
    torch.testing.assert_close(
        imu.get_data()["specific_force"],
        torch.tensor([[omega, -omega, 0.0]]).expand(2, -1),
    )
