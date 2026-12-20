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

"""Unit tests for Robot-Policy composition and declarative YAML configuration."""

from __future__ import annotations

from collections.abc import Iterator
from importlib import metadata
from pathlib import Path
from typing import Any

import pytest

from embodichain import policy_registry as pr
from embodichain import robot_registry as rr
from embodichain.lab.policy import (
    compose_from_yaml,
    compose_robot_policy,
    load_robot_policy_config,
)
from embodichain.lab.sim.cfg import RobotCfg

pytestmark = pytest.mark.no_sim


class _FakeRobotCfg(RobotCfg):
    def __init__(self, **kwargs: Any) -> None:
        self.custom_gain = kwargs.pop("custom_gain", 10.0)
        self.variant_tag = kwargs.pop("variant_tag", "base")
        super().__init__(
            uid=kwargs.pop("uid", "fake_robot"),
            control_parts=kwargs.pop("control_parts", {"locomotion": ["j0", "j1"]}),
        )

    @classmethod
    def from_dict(cls, init_dict: dict[str, Any]) -> _FakeRobotCfg:
        return cls(**init_dict)

    def validate(self) -> None:
        return None


@pytest.fixture
def fake_registries(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    robot_catalog = {
        "FakeQuad": {
            "class_path": f"{__name__}:_FakeRobotCfg",
            "vendor": "acme",
            "morphology": "quadruped",
            "arm_count": 0,
            "dof": 2,
            "control_parts": {"locomotion": 2},
            "defaults": {"custom_gain": 20.0},
            "default_variant": "v1",
            "variants": {
                "v1": {
                    "dof": 2,
                    "control_parts": {"locomotion": 2},
                    "defaults": {"variant_tag": "v1"},
                },
                "v2": {
                    "dof": 2,
                    "control_parts": {"locomotion": 2},
                    "defaults": {"variant_tag": "v2"},
                },
            },
        },
        "FakeMulti": {
            "class_path": f"{__name__}:_FakeRobotCfg",
            "dof": 2,
            "control_parts": {"locomotion": 2},
        },
    }
    policy_catalog = {
        "fake-walk": {
            "policy_id": "fake-walk",
            "title": "Fake Walk",
            "description": "Default velocity walk",
            "family": "rl_bundle",
            "provider_path": "fake_mod:FakeProvider",
            "robot": {
                "robot_id": "FakeQuad",
                "variants": ("v1",),
                "default_variant": "v1",
                "control_parts": ("locomotion",),
                "required_dof": 2,
                "robot_overrides": {"custom_gain": 50.0},
            },
            "runtime": {
                "physics_backends": ("newton",),
                "default_physics_backend": "newton",
                "physics_dt": 0.005,
                "sim_steps_per_control": 4,
                "supports_session_attach": True,
            },
            "interface": {
                "kind": "velocity_command",
                "execution_mode": "continuous",
                "default_command": (0.3, 0.0, 0.0),
            },
            "default_for_robot": True,
        },
        "fake-sit": {
            "policy_id": "fake-sit",
            "title": "Fake Sit",
            "description": "Secondary policy",
            "family": "onnx_controller",
            "provider_path": "fake_mod:FakeProvider",
            "robot": {
                "robot_id": "FakeQuad",
                "control_parts": ("locomotion",),
            },
            "runtime": {
                "physics_backends": ("default", "newton"),
                "default_physics_backend": "default",
                "physics_dt": 0.005,
                "sim_steps_per_control": 4,
            },
            "default_for_robot": False,
        },
        "multi-a": {
            "policy_id": "multi-a",
            "title": "Multi A",
            "description": "Ambiguous A",
            "family": "onnx_controller",
            "provider_path": "fake_mod:FakeProvider",
            "robot": {"robot_id": "FakeMulti"},
            "runtime": {
                "physics_backends": ("newton",),
                "default_physics_backend": "newton",
                "physics_dt": 0.005,
                "sim_steps_per_control": 4,
            },
        },
        "multi-b": {
            "policy_id": "multi-b",
            "title": "Multi B",
            "description": "Ambiguous B",
            "family": "onnx_controller",
            "provider_path": "fake_mod:FakeProvider",
            "robot": {"robot_id": "FakeMulti"},
            "runtime": {
                "physics_backends": ("newton",),
                "default_physics_backend": "newton",
                "physics_dt": 0.005,
                "sim_steps_per_control": 4,
            },
        },
    }

    class _MockEP:
        def __init__(self, name: str, group: str, value: Any) -> None:
            self.name = name
            self.group = group
            self.value = name
            self._value = value

        def load(self) -> Any:
            return self._value

    entries = {
        "embodichain.robots": [
            _MockEP("test_robots", "embodichain.robots", robot_catalog)
        ],
        "embodichain.policies": [
            _MockEP("test_policies", "embodichain.policies", policy_catalog)
        ],
    }
    rr._robot_specs.cache_clear()
    pr.clear_policy_registry_cache()
    pr._MANUAL_SPECS.clear()

    def fake_eps(*, group: str | None = None) -> list[Any]:
        if group is None:
            return [ep for items in entries.values() for ep in items]
        return list(entries.get(group, ()))

    monkeypatch.setattr(rr.metadata, "entry_points", fake_eps)
    monkeypatch.setattr(pr.metadata, "entry_points", fake_eps)
    yield
    pr._MANUAL_SPECS.clear()
    pr.clear_policy_registry_cache()
    rr._robot_specs.cache_clear()


def test_compose_auto_selects_default_and_respects_override_precedence(
    fake_registries: None,
) -> None:
    """Override precedence: catalog < variant < policy.robot_overrides < caller overrides."""
    composed = compose_robot_policy("FakeQuad")
    assert composed.policy_spec.policy_id == "fake-walk"
    assert composed.variant == "v1"
    assert composed.physics_backend == "newton"
    assert composed.control_timing.step_dt == pytest.approx(0.02)
    assert composed.robot_cfg.custom_gain == 50.0
    assert composed.robot_cfg.variant_tag == "v1"

    overridden = compose_robot_policy(
        "FakeQuad", "fake-walk", robot_overrides={"custom_gain": 99.0}
    )
    assert overridden.robot_cfg.custom_gain == 99.0


def test_compose_rejects_ambiguous_multi_policy_and_incompatibilities(
    fake_registries: None,
) -> None:
    """Ambiguous default-less robots and incompatible backend/variant raise ValueError."""
    with pytest.raises(ValueError, match="Multiple policies match"):
        compose_robot_policy("FakeMulti")

    with pytest.raises(ValueError, match="Incompatible robot/policy"):
        compose_robot_policy("FakeQuad", "fake-walk", variant="v2")

    with pytest.raises(ValueError, match="physics backends"):
        compose_robot_policy("FakeQuad", "fake-walk", physics_backend="default")


def test_compose_accepts_existing_robot_cfg_without_mutation(
    fake_registries: None,
) -> None:
    """Passing a RobotCfg validates control_parts and deep-copies the input config."""
    cfg = _FakeRobotCfg(uid="caller_quad", custom_gain=77.0)
    composed = compose_robot_policy(cfg, "fake-walk")
    assert composed.robot_id == "FakeQuad"
    assert composed.robot_cfg is not cfg
    assert composed.robot_cfg.uid == "caller_quad"
    assert composed.robot_cfg.custom_gain == 77.0

    bad_cfg = _FakeRobotCfg(control_parts={"arm": ["j0"]})
    with pytest.raises(ValueError, match="control_parts"):
        compose_robot_policy(bad_cfg, "fake-walk")


def test_declarative_yaml_composition_round_trip(
    fake_registries: None, tmp_path: Path
) -> None:
    """RobotPolicyCfg loads YAML, resolves relative paths, and composes cleanly."""
    cfg_path = tmp_path / "launch.yaml"
    cfg_path.write_text(
        """
schema_version: 1
robot:
  class_type: FakeQuad
  variant: v1
  overrides:
    custom_gain: 88.0
policy:
  id: fake-walk
  device: cpu
  command: [0.5, 0.0, 0.1]
  cache_dir: ./local_cache
runtime:
  physics: newton
  renderer: hybrid
  sim_device: cpu
  viewer: false
  headless: true
  duration: 3.0
""".strip(),
        encoding="utf-8",
    )
    parsed = load_robot_policy_config(cfg_path)
    assert parsed.policy.cache_dir == str((tmp_path / "local_cache").resolve())
    opts = parsed.to_run_options()
    assert opts.headless is True
    assert opts.viewer is False
    assert opts.command == (0.5, 0.0, 0.1)
    assert opts.duration == 3.0

    composed, _ = compose_from_yaml(cfg_path)
    assert composed.robot_id == "FakeQuad"
    assert composed.robot_cfg.custom_gain == 88.0
    assert composed.policy_overrides["command"] == (0.5, 0.0, 0.1)
    assert composed.cache_dir == (tmp_path / "local_cache").resolve()


def test_attach_always_resets_controller_and_options_configclass_merge(
    fake_registries: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """attach() resets even when command=None; PlaygroundRunOptions is @configclass and preserves explicit CLI defaults."""
    import re
    from types import SimpleNamespace

    from embodichain.lab.policy.playground import _merge_options
    from embodichain.lab.policy.provider import (
        ArtifactStatus,
        PlaygroundRunOptions,
        PreparedArtifacts,
    )
    from embodichain.utils.configclass import is_configclass

    assert is_configclass(PlaygroundRunOptions)

    # Explicit default-valued CLI flags (gpu_id=0, keymap='wasd', viewer=True) beat YAML settings.
    yaml_opts = PlaygroundRunOptions(
        viewer=False, headless=True, gpu_id=1, keymap="arrows"
    )
    cli_opts = PlaygroundRunOptions(
        viewer=True,
        headless=False,
        gpu_id=0,
        keymap="wasd",
        explicit_fields=("viewer", "headless", "web", "gpu_id", "keymap"),
    )
    merged = _merge_options(yaml_opts, cli_opts)
    assert merged.viewer is True
    assert merged.headless is False
    assert merged.gpu_id == 0
    assert merged.keymap == "wasd"

    # attach() always calls reset() after bind(), preserving default_command when command=None.
    events: list[tuple[str, Any]] = []

    class _FakeController:
        def bind(self, robot: Any, *, sim: Any = None, env: Any = None) -> None:
            del robot, sim, env
            events.append(("bind", None))

        def reset(self, *, command: Any = None) -> None:
            events.append(("reset", command))

    class _FakeProvider:
        def check_dependencies(self, spec: Any) -> tuple[str, ...]:
            del spec
            return ()

        def artifact_status(self, spec: Any, *, cache_dir: Path) -> ArtifactStatus:
            del spec
            return ArtifactStatus(ready=True, cache_dir=cache_dir)

        def prepare(
            self,
            spec: Any,
            *,
            cache_dir: Path,
            revision: Any = None,
            offline: bool = False,
        ) -> PreparedArtifacts:
            del spec, revision, offline
            return PreparedArtifacts(cache_dir=cache_dir)

        def create_controller(
            self,
            composed: Any,
            *,
            artifacts: Any,
            device: str = "cpu",
            config_overrides: Any = None,
        ) -> Any:
            del composed, artifacts, device, config_overrides
            return _FakeController()

    import embodichain.lab.policy.composition as comp_mod

    monkeypatch.setattr(
        comp_mod, "resolve_policy_provider", lambda spec: _FakeProvider()
    )
    composed = compose_robot_policy("FakeQuad", "fake-sit")
    composed.attach(SimpleNamespace(), auto_prepare=False)
    assert events == [("bind", None), ("reset", None)]

    # Verify the YAML snippet documented in docs/source/guides/policy_playground.md loads cleanly.
    guide_path = (
        Path(__file__).resolve().parents[3] / "docs/source/guides/policy_playground.md"
    )
    yaml_blocks = re.findall(
        r"```yaml\n(.*?)\n```", guide_path.read_text(encoding="utf-8"), flags=re.DOTALL
    )
    assert yaml_blocks
    guide_yaml = tmp_path / "guide_example.yaml"
    guide_yaml.write_text(yaml_blocks[0], encoding="utf-8")
    loaded = load_robot_policy_config(guide_yaml)
    assert loaded.robot.class_type == "UnitreeG1"
    assert loaded.policy.id == "g1-flat-ppo-newton"
    assert loaded.policy.command == [0.5, 0.0, 0.0]
    assert loaded.runtime.physics == "newton"
