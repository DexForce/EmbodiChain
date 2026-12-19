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
