# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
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

"""Tests for gym_utils module."""

from __future__ import annotations


import argparse
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import gymnasium.spaces
import numpy as np
import pytest
import torch

from tensordict import TensorDict

from embodichain.lab.task_program.integrations import IntegrationFingerprintMismatch
from embodichain.lab.gym.utils.registration import get_env_spec
from embodichain.lab.gym.utils.gym_utils import (
    add_env_launcher_args_to_parser,
    build_env_cfg_from_args,
    build_trajectory_buffer,
    config_to_cfg,
    convert_observation_to_space,
    DEFAULT_MANAGER_MODULES,
    load_trajectory,
    merge_args_with_gym_config,
    init_rollout_buffer_from_config,
    init_rollout_buffer_from_gym_space,
)
from embodichain.extensions.robots import URRobotCfg
from embodichain.lab.sim.cfg import DefaultPhysicsCfg, NewtonPhysicsCfg
from embodichain.lab.sim.sensors import CameraCfg
from embodichain.utils.utility import load_config, save_config
from embodichain.lab.gym.utils.composition import resolve_gym_components

_REPOSITORY_ROOT = Path(__file__).parents[3]
_CUBE_GYM_CONFIG_PATH = (
    _REPOSITORY_ROOT
    / "extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.ur5.yaml"
)
_CUBE_TASK_PROGRAM_DIR = _CUBE_GYM_CONFIG_PATH.parent / "task_program"
_CUBE_INTEGRATION_PATH = _CUBE_TASK_PROGRAM_DIR / "integration.yaml"
_CUBE_ENVIRONMENT_PATH = _CUBE_GYM_CONFIG_PATH.parent / "envs/default.yaml"
_COMPONENT_ROOT = (
    _REPOSITORY_ROOT / "extensions/src/embodichain/extensions/tasks/configs/components"
)
_CUBE_POLICY_PATH = _COMPONENT_ROOT / "execution_policies/trajectory_open_loop.yaml"
_CUBE_EMBODIMENT_PATH = _COMPONENT_ROOT / "embodiments/ur5_dh_pgi_140_80.yaml"
_TABLEWARE_CONFIG_ROOT = (
    _REPOSITORY_ROOT
    / "extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/tableware"
)
CUBE_ROBOT_PROFILE_ID = "ur5_dh_pgi_140_80"
CUBE_SCENE_REGISTRY_ID = "task_program_repeated_pick_place"


@pytest.mark.parametrize(
    "scene, resource",
    [
        ("office", "RoboSplatterOfficeGS/asset.usda"),
        ("discoverse", "DiscoverseLab3GS/asset.usda"),
        ("robosimgs", "RoboSimGSTabletopGS/asset.usda"),
    ],
)
def test_gaussian_task_backgrounds_allow_replication_with_original_coordinates(
    scene: str, resource: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Official tasks retain authored USD placement for native replication."""
    from embodichain.data import get_data_path

    source = tmp_path / "asset.usda"
    source.write_text('#usda 1.0\ndef Xform "Asset" { def Xform "Visual" {} }\n')

    def resolve(reference: str, *args, **kwargs) -> str:
        if reference == resource:
            return str(source)
        return get_data_path(reference, *args, **kwargs)

    monkeypatch.setattr("embodichain.data.get_data_path", resolve)
    path = (
        _REPOSITORY_ROOT
        / "extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/gaussian_pick_place"
        / f"task.{scene}.yaml"
    )
    raw = load_config(path)
    raw["num_envs"] = 4
    cfg = config_to_cfg(raw, source_path=path)
    background = next(
        item for item in cfg.visual_object if item.uid == "scan_background"
    )
    assert cfg.num_envs == 4
    assert background.source.file_path == str(source)
    assert background.source.source_prim_path == "/Asset/Visual"
    assert background.source_pose_mode == "preserve"
    assert tuple(background.init_rot) == (0, 0, 0)
    assert background.visuals is None
    assert cfg.sim_cfg.render_cfg.gaussian.apply_display_srgb is False


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        (
            {"joint_drive_props": {"target_mode": {"axle": "invalid"}}},
            "Unsupported joint target mode",
        ),
        (
            {"joint_drive_props": {"passive_damping": {"axle": -1}}},
            "finite and nonnegative",
        ),
        ({"joint_drive_props": {"stiffness": {"axle": 0}}}, "names no existing entry"),
        (
            {"link_attrs": {"finger": {"link_names_expr": ["blade"]}}},
            "repeats component link groups",
        ),
    ],
)
def test_embodiment_tool_overrides_reject_invalid_rules(
    tmp_path: Path, overrides: dict, error: str
) -> None:
    """Reject invalid tool calibration before constructing a robot or world."""
    component = {
        "embodiment_id": "test_robot",
        "sensor": [],
        "simulation": {
            "joint_drive_props": {
                "target_mode": {"arm": 3},
                "passive_damping": {"finger": 1},
                "stiffness": {"arm": 10},
            },
            "link_attrs": {"finger": {"link_names_expr": ["finger"]}},
        },
    }
    config = {"embodiment": {"component": "robot.yaml", "overrides": overrides}}
    with pytest.raises(ValueError, match=error):
        resolve_gym_components(
            config, base_dir=tmp_path, component_sources={"robot.yaml": component}
        )


@pytest.fixture
def camera_component(tmp_path: Path) -> tuple[dict, dict]:
    """An embodiment with independently calibrated world and mounted cameras."""
    component = {
        "embodiment_id": "camera_calibration",
        "simulation": {
            "uid": "TestRobot",
            "sensors": [
                {
                    "sensor_type": "Camera",
                    "uid": "wrist",
                    "intrinsics": [430, 430, 480, 270],
                    "extrinsics": {
                        "parent": "hand",
                        "pos": [0.1, 0, 0.065],
                        "quat": [0, 0, 0, 1],
                    },
                }
            ],
        },
        "sensor": [
            {
                "sensor_type": "Camera",
                "uid": "third",
                "width": 960,
                "height": 540,
                "intrinsics": [700, 700, 480, 270],
                "extrinsics": {"eye": [1, -2, 3], "target": [0, 0, 0], "up": None},
                "enable_color": True,
                "enable_depth": False,
            }
        ],
    }
    config = {
        "id": "EmbodiedEnv-v1",
        "physics": "default",
        "env": {},
        "embodiment": {"component": "embodiment.yaml"},
    }
    save_config(tmp_path / "embodiment.yaml", component)
    return config, component


@pytest.mark.parametrize("snapshot", [False, True])
def test_camera_overrides_preserve_mounts_and_do_not_mutate_components(
    camera_component: tuple[dict, dict],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    snapshot: bool,
) -> None:
    """File and file-free composition preserve untargeted fields and later loads."""
    config, component = camera_component
    config["embodiment"]["camera_overrides"] = {
        "third": {
            "intrinsics": [480, 480, 480, 270],
            "extrinsics": {"eye": [-1, -2, 3]},
        },
        "wrist": {"extrinsics": {"pos": [0.2, 0, 0.065]}},
    }
    original_config, original_component = deepcopy(config), deepcopy(component)
    sources = {"embodiment.yaml": component} if snapshot else None
    if snapshot:
        from embodichain.lab.gym.utils import _component_composition

        def forbidden(*args, **kwargs):
            raise AssertionError("Snapshot composition reopened a component")

        monkeypatch.setattr(_component_composition, "load_config", forbidden)
        monkeypatch.setattr(_component_composition, "resolve_config_path", forbidden)
    resolved = resolve_gym_components(
        config, base_dir=tmp_path, component_sources=sources
    )
    third = resolved.config["sensor"][0]
    wrist = resolved.config["robot"]["sensors"][0]
    expected_third = deepcopy(component["sensor"][0])
    expected_third["intrinsics"] = [480, 480, 480, 270]
    expected_third["extrinsics"]["eye"] = [-1, -2, 3]
    expected_wrist = deepcopy(component["simulation"]["sensors"][0])
    expected_wrist["extrinsics"]["pos"] = [0.2, 0, 0.065]
    assert third == expected_third
    assert wrist == expected_wrist
    cfg = config_to_cfg(
        config, source_path=tmp_path / "task.yaml", component_sources=sources
    )
    assert cfg.sensor[0].extrinsics.eye == [-1, -2, 3]
    assert cfg.robot.sensors[0].extrinsics.parent == "hand"
    assert cfg.robot.sensors[0].extrinsics.quat == [0, 0, 0, 1]
    assert config == original_config
    assert component == original_component
    third["extrinsics"]["eye"][0] = 999
    plain = deepcopy(config)
    plain["embodiment"].pop("camera_overrides")
    reloaded = resolve_gym_components(
        plain, base_dir=tmp_path, component_sources=sources
    )
    assert reloaded.config["sensor"] == component["sensor"]
    assert reloaded.config["robot"]["sensors"] == component["simulation"]["sensors"]


@pytest.mark.parametrize(
    ("uid", "extrinsics", "expected"),
    [
        (
            "third",
            {"pos": [1, 2, 3], "quat": [0, 0, 0, 1]},
            {"pos": [1, 2, 3], "quat": [0, 0, 0, 1]},
        ),
        (
            "wrist",
            {"eye": [0, 0, 0], "target": [0, 1, 0]},
            {"parent": "hand", "eye": [0, 0, 0], "target": [0, 1, 0]},
        ),
    ],
)
def test_camera_override_switches_complete_pose_representation(
    camera_component: tuple[dict, dict],
    tmp_path: Path,
    uid: str,
    extrinsics: dict,
    expected: dict,
) -> None:
    """A complete alternative pose clears stale fields and retains mount identity."""
    config, _ = camera_component
    config["embodiment"]["camera_overrides"] = {uid: {"extrinsics": extrinsics}}
    resolved = resolve_gym_components(config, base_dir=tmp_path).config
    sensors = {
        s["uid"]: s for s in [*resolved["sensor"], *resolved["robot"]["sensors"]]
    }
    assert sensors[uid]["extrinsics"] == expected


@pytest.mark.parametrize(
    ("patch", "match"),
    [
        ([], "UID-keyed mapping"),
        ({"unknown": {"intrinsics": [480, 480, 480, 270]}}, "explicitly declared"),
        ({3: {"intrinsics": [480, 480, 480, 270]}}, "UID.*string"),
        ({"third": {}}, "must override"),
        ({"third": {"width": 800}}, "unsupported fields"),
        ({"third": {"enable_depth": True}}, "unsupported fields"),
        ({"third": {"intrinsics": [480, 480, 480]}}, "4 finite numbers"),
        ({"third": {"intrinsics": [True, 480, 480, 270]}}, "4 finite numbers"),
        ({"third": {"intrinsics": [float("nan"), 480, 480, 270]}}, "4 finite numbers"),
        ({"third": {"intrinsics": [480, 0, 480, 270]}}, "focal lengths"),
        ({"wrist": {"extrinsics": {"parent": "other_hand"}}}, "unsupported fields"),
        (
            {"third": {"extrinsics": {"pos": [0, 0, 0], "eye": [1, 0, 0]}}},
            "either pos/quat",
        ),
        ({"third": {"extrinsics": {"pos": [0, 0, 0]}}}, "changing representation"),
        ({"third": {"extrinsics": {"target": [1, -2, 3]}}}, "distinct eye/target"),
        ({"third": {"extrinsics": {"up": [0, 0, 0]}}}, "nonzero up"),
        ({"third": {"extrinsics": {"up": None}}}, "3 finite numbers"),
        ({"third": {"extrinsics": {"up": [-1, 2, -3]}}}, "parallel"),
        ({"third": {"extrinsics": {"eye": [0, 0, float("inf")]}}}, "finite numbers"),
        ({"wrist": {"extrinsics": {"quat": [0, 0, 0, 2]}}}, "unit XYZW"),
        ({"wrist": {"extrinsics": {"pos": [1, 2]}}}, "3 finite numbers"),
    ],
)
def test_camera_overrides_reject_invalid_calibration_before_world(
    camera_component: tuple[dict, dict], tmp_path: Path, patch: object, match: str
) -> None:
    """Closed calibration overrides cannot change sensor identity or emit invalid poses."""
    config, _ = camera_component
    config["embodiment"]["camera_overrides"] = patch
    with pytest.raises((TypeError, ValueError), match=match):
        resolve_gym_components(config, base_dir=tmp_path)


@pytest.mark.parametrize(
    "invalid_target", ["duplicate", "ContactSensor", "StereoCamera"]
)
def test_camera_overrides_reject_ambiguous_or_non_camera_targets(
    camera_component: tuple[dict, dict], tmp_path: Path, invalid_target: str
) -> None:
    """UID lookup covers both declared lists and accepts ordinary cameras only."""
    config, component = camera_component
    config["embodiment"]["camera_overrides"] = {
        "third": {"intrinsics": [480, 480, 480, 270]}
    }
    if invalid_target == "duplicate":
        component["simulation"]["sensors"][0]["uid"] = "third"
        match = "Duplicate sensor uid"
    else:
        component["sensor"][0]["sensor_type"] = invalid_target
        match = "ordinary Camera"
    with pytest.raises(ValueError, match=match):
        resolve_gym_components(
            config, base_dir=tmp_path, component_sources={"embodiment.yaml": component}
        )


def test_env_launcher_args_include_physics():
    """Test that launcher args expose the physics backend config selector."""
    parser = argparse.ArgumentParser()
    add_env_launcher_args_to_parser(parser)

    default_args = parser.parse_args([])
    assert default_args.physics == "default"
    assert default_args.device is None

    newton_args = parser.parse_args(["--physics", "newton"])
    assert newton_args.physics == "newton"
    assert newton_args.device is None


def test_env_launcher_can_disable_configured_sensor_acquisition():
    """The launcher switch preserves the config while disabling sensors."""
    parser = argparse.ArgumentParser()
    add_env_launcher_args_to_parser(parser, require_gym_config=True)

    args = parser.parse_args(["--gym_config", "task.yaml", "--disable-sensor"])
    merged = merge_args_with_gym_config(
        args,
        {"id": "Dummy-v0", "physics": "default", "enable_sensor": True},
    )

    assert args.disable_sensor is True
    assert merged["enable_sensor"] is False

    underscore_args = parser.parse_args(
        ["--gym_config", "task.yaml", "--disable_sensor"]
    )
    assert underscore_args.disable_sensor is True


def test_required_gym_launcher_preserves_device_when_omitted() -> None:
    """A config-backed launcher does not manufacture a CPU override."""
    parser = argparse.ArgumentParser()
    add_env_launcher_args_to_parser(parser, require_gym_config=True)
    args = parser.parse_args(["--gym_config", "newton.yaml"])
    gym_config = {"physics": "newton", "device": "cuda:1"}

    merged_config = merge_args_with_gym_config(args, gym_config)

    assert args.device is None
    assert merged_config["device"] == "cuda:1"


def test_required_gym_launcher_applies_explicit_cpu_device() -> None:
    """An explicit CPU selection overrides a Newton config uniformly."""
    parser = argparse.ArgumentParser()
    add_env_launcher_args_to_parser(parser, require_gym_config=True)
    args = parser.parse_args(["--gym_config", "newton.yaml", "--device", "cpu"])

    merged_config = merge_args_with_gym_config(args, {"physics": "newton"})

    assert merged_config["device"] == "cpu"


def test_merge_args_with_gym_config_rejects_physics_override():
    """A launcher cannot change the backend owned by a Gym config file."""
    parser = argparse.ArgumentParser()
    add_env_launcher_args_to_parser(parser, require_gym_config=True)
    args = parser.parse_args(["--gym_config", "default.yaml", "--physics", "newton"])

    with pytest.raises(ValueError, match="cannot override a file-owned backend"):
        merge_args_with_gym_config(args, {"physics": "default"})


def test_merge_args_with_gym_config_accepts_declared_physics():
    """The optional launcher value may confirm the file-owned backend."""
    parser = argparse.ArgumentParser()
    add_env_launcher_args_to_parser(parser, require_gym_config=True)
    args = parser.parse_args(["--gym_config", "newton.yaml", "--physics", "newton"])

    merged_config = merge_args_with_gym_config(args, {"physics": "newton"})

    assert merged_config["physics"] == "newton"


def test_config_to_cfg_requires_explicit_physics_backend():
    """Inline Gym configs cannot rely on an implicit Default backend."""
    config = {"id": "EmbodiedEnv-v1", "env": {}, "robot": {"uid": "robot"}}

    with pytest.raises(ValueError, match="explicitly declare physics"):
        config_to_cfg(config, manager_modules=DEFAULT_MANAGER_MODULES)


@pytest.mark.parametrize(
    ("action", "message"),
    [
        ({"func": "Delta" + "Qpos" + "Term", "params": {}}, "removed class"),
        (
            {
                "func": "RelativeJointPositionAction",
                "mode": "pre",
                "params": {"part_name": "arm"},
            },
            "removed field 'mode'",
        ),
    ],
)
def test_config_to_cfg_rejects_removed_action_protocol(
    action: dict[str, object], message: str
) -> None:
    """Action decoding fails with an explicit migration error."""
    config = {
        "id": "RemovedActionProtocol-v1",
        "physics": "default",
        "env": {"actions": {"arm_action": action}},
        "robot": {"uid": "robot"},
    }

    with pytest.raises(ValueError, match=message):
        config_to_cfg(config, manager_modules=DEFAULT_MANAGER_MODULES)


def test_config_to_cfg_migrates_published_default_position_term() -> None:
    """Published pretrained locomotion snapshots remain loadable after renaming."""
    config = {
        "id": "LegacyLocomotion-v1",
        "physics": "default",
        "env": {
            "actions": {
                "joint_position": {
                    "func": "DefaultJointPositionTerm",
                    "params": {},
                }
            }
        },
        "robot": {"uid": "robot"},
    }

    cfg = config_to_cfg(config, manager_modules=DEFAULT_MANAGER_MODULES)

    assert cfg.actions.joint_position.contract == "joint_position.default_offset@1"
    assert cfg.actions.joint_position.func.__name__ == "DefaultJointPositionAction"
    assert cfg.actions.joint_position.params["clip"] is None


def test_config_to_cfg_rejects_conflicting_action_declarations() -> None:
    """A YAML action cannot silently discard either semantic declaration."""
    config = {
        "id": "ConflictingActionDeclarations-v1",
        "physics": "default",
        "env": {
            "actions": {
                "joint_position": {
                    "func": "JointVelocityAction",
                    "contract": "joint_position.absolute@1",
                    "params": {"part_name": "arm"},
                }
            }
        },
        "robot": {"uid": "robot"},
    }

    with pytest.raises(ValueError, match="both 'func' and 'contract'"):
        config_to_cfg(config, manager_modules=DEFAULT_MANAGER_MODULES)


@pytest.mark.parametrize("backend", (None, True, "Default", " newton"))
def test_config_to_cfg_rejects_invalid_physics_backend(backend: object) -> None:
    """Only the two exact public backend names are accepted."""
    config = {
        "id": "EmbodiedEnv-v1",
        "physics": backend,
        "env": {},
        "robot": {"uid": "robot"},
    }

    with pytest.raises(ValueError, match="exactly 'default' or 'newton'"):
        config_to_cfg(config, manager_modules=DEFAULT_MANAGER_MODULES)


@pytest.mark.parametrize(
    ("backend", "physics_config", "field_name"),
    (
        ("default", {"requires_grad": True}, "requires_grad"),
        ("newton", {"enable_ccd": True}, "enable_ccd"),
    ),
)
def test_config_to_cfg_rejects_other_backend_physics_fields(
    backend: str,
    physics_config: dict[str, object],
    field_name: str,
) -> None:
    """Backend-native world fields must match the declared backend."""
    config = {
        "id": "EmbodiedEnv-v1",
        "physics": backend,
        "physics_config": physics_config,
        "env": {},
        "robot": {"uid": "robot"},
    }

    with pytest.raises(
        ValueError,
        match=rf"physics_config does not match.*{backend}.*{field_name}",
    ):
        config_to_cfg(config, manager_modules=DEFAULT_MANAGER_MODULES)


@pytest.mark.parametrize(
    ("backend", "physics_config", "config_type"),
    (
        ("default", {"enable_ccd": True, "num_substeps": 2}, DefaultPhysicsCfg),
        ("newton", {"num_substeps": 2}, NewtonPhysicsCfg),
    ),
)
def test_config_to_cfg_builds_declared_physics_config(
    backend: str,
    physics_config: dict[str, object],
    config_type: type[DefaultPhysicsCfg] | type[NewtonPhysicsCfg],
) -> None:
    """Each file constructs only the physics config type it declares."""
    config = {
        "id": "EmbodiedEnv-v1",
        "physics": backend,
        "physics_config": physics_config,
        "env": {},
        "robot": {"uid": "robot"},
    }

    cfg = config_to_cfg(config, manager_modules=DEFAULT_MANAGER_MODULES)

    assert type(cfg.sim_cfg.physics_cfg) is config_type
    for name, value in physics_config.items():
        assert getattr(cfg.sim_cfg.physics_cfg, name) == value


@pytest.mark.parametrize(
    ("backend", "expected_device"),
    (("default", "cpu"), ("newton", "cuda:0")),
    ids=("default", "newton"),
)
def test_config_to_cfg_preserves_backend_device_default(
    backend: str,
    expected_device: str,
) -> None:
    """Omitting device keeps the selected backend's own default."""
    config = {
        "id": "EmbodiedEnv-v1",
        "physics": backend,
        "env": {},
        "robot": {"uid": "robot"},
    }

    cfg = config_to_cfg(config, manager_modules=DEFAULT_MANAGER_MODULES)

    assert cfg.sim_cfg.device == expected_device


def test_config_to_cfg_applies_explicit_cpu_to_newton() -> None:
    """The shared device field explicitly selects Newton CPU execution."""
    config = {
        "id": "EmbodiedEnv-v1",
        "physics": "newton",
        "device": "cpu",
        "env": {},
        "robot": {"uid": "robot"},
    }

    cfg = config_to_cfg(config, manager_modules=DEFAULT_MANAGER_MODULES)

    assert cfg.sim_cfg.device == "cpu"


def test_expert_rollout_payloads_use_validity_and_preserve_rgbd_dtypes() -> None:
    """Only written frames are valid, including after episode row reuse."""
    from embodichain.lab.gym.envs.embodied_env import EmbodiedEnv

    observation = TensorDict(
        {
            "rgb": torch.arange(96, dtype=torch.uint8).reshape(2, 3, 4, 4),
            "depth": torch.full((2, 3, 4), 0.375, dtype=torch.float32),
        },
        batch_size=[2],
    )
    buffer = init_rollout_buffer_from_gym_space(
        convert_observation_to_space(observation),
        gymnasium.spaces.Box(-1, 1, shape=(2, 1), dtype=np.float32),
        max_episode_steps=4,
        num_envs=2,
    )
    assert buffer.batch_size == torch.Size([2, 4])
    assert not buffer["valid"].any()
    assert (buffer["episode_step"] == -1).all()
    buffer["obs"][:, 0] = observation
    buffer["valid"][:, 0] = True
    torch.testing.assert_close(buffer["obs", "rgb"][:, 0], observation["rgb"])
    torch.testing.assert_close(buffer["obs", "depth"][:, 0], observation["depth"])

    env = SimpleNamespace(rollout_buffer=buffer)
    EmbodiedEnv._clear_expert_rollout_rows(env, torch.tensor([0]))
    assert not buffer["valid"][0].any()
    assert buffer["valid"][1].tolist() == [True, False, False, False]
    torch.testing.assert_close(buffer["obs", "depth"][1, 0], observation["depth"][1])


class TestInitRolloutBufferFromConfig:
    """Tests for init_rollout_buffer_from_config function."""

    @pytest.mark.parametrize("enabled", [False, True])
    def test_mounted_sensors_share_runtime_and_recording_declarations(
        self, enabled: bool
    ) -> None:
        config = {
            "id": "EmbodiedEnv-v1",
            "physics": "default",
            "enable_sensor": enabled,
            "env": {},
            "robot": {
                "uid": "robot",
                "enable_sensor": not enabled,
                "sensors": [
                    {
                        "sensor_type": "StereoCamera",
                        "uid": "wrist",
                        "width": 16,
                        "height": 12,
                        "enable_mask": True,
                        "extrinsics": {"parent": "tool"},
                    }
                ],
            },
            "sensor": [
                {"sensor_type": "Camera", "uid": "fixed", "width": 8, "height": 6}
            ],
        }
        cfg = config_to_cfg(config)
        assert cfg.robot.enable_sensor is enabled
        assert config["robot"]["enable_sensor"] is not enabled
        buffer = init_rollout_buffer_from_config(
            config, max_episode_steps=2, batch_size=1, state_dim=7
        )
        if enabled:
            assert set(buffer["obs", "sensor"].keys()) == {"fixed", "wrist"}
            assert buffer["obs", "sensor", "wrist", "color"].shape == (1, 2, 12, 16, 4)
            assert buffer["obs", "sensor", "wrist", "color_right"].shape == (
                1,
                2,
                12,
                16,
                4,
            )
            assert buffer["obs", "sensor", "wrist", "mask"].shape == (1, 2, 12, 16)
        else:
            assert "sensor" not in buffer["obs"]

    def test_multi_robot_rollout_includes_all_mounted_cameras(self) -> None:
        robots = [
            {
                "uid": uid,
                "sensors": [
                    {
                        "sensor_type": "Camera",
                        "uid": uid + "_wrist",
                        "width": width,
                        "height": 6,
                        "extrinsics": {"parent": "tool"},
                    }
                ],
            }
            for uid, width in (("east", 16), ("west", 12))
        ]
        config = {"env": {}, "robot": {"robots": robots}}
        buffer = init_rollout_buffer_from_config(config, 2, 1, 7)
        for uid, width in (("east", 16), ("west", 12)):
            assert buffer["obs", "sensor", uid + "_wrist", "color"].shape == (
                1,
                2,
                6,
                width,
                4,
            )
        robots[1]["sensors"][0]["uid"] = "east_wrist"
        with pytest.raises(ValueError, match="Duplicate sensor"):
            init_rollout_buffer_from_config(config, 2, 1, 7)

    def test_robot_default_sensors_are_included_in_component_buffer(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "embodichain.extensions.robots.agilex.cobotmagic.cfg.get_data_path",
            lambda value: value,
        )
        config = {
            "embodiment": {
                "component": "embodichain/extensions/tasks/configs/components/embodiments/cobotmagic.yaml"
            },
            "env": {},
        }
        buffer = init_rollout_buffer_from_config(
            config, max_episode_steps=1, batch_size=1, state_dim=16
        )
        assert set(buffer["obs", "sensor"].keys()) == {
            "cam_high",
            "cam_right_wrist",
            "cam_left_wrist",
        }
        assert buffer["obs", "sensor", "cam_right_wrist", "mask"].shape == (
            1,
            1,
            480,
            640,
        )

    def test_basic_rollout_buffer(self):
        """Test that basic rollout buffer is created correctly."""
        config = {
            "sensor": [],
            "env": {},
        }

        buffer = init_rollout_buffer_from_config(
            config=config,
            max_episode_steps=100,
            batch_size=4,
            state_dim=7,
            device="cpu",
        )

        assert isinstance(buffer, TensorDict)
        assert buffer.batch_size == torch.Size([4, 100])

        # Check obs structure
        assert "obs" in buffer
        assert "robot" in buffer["obs"]
        assert "qpos" in buffer["obs"]["robot"]
        assert "qvel" in buffer["obs"]["robot"]
        assert "qf" in buffer["obs"]["robot"]

        # Check shapes
        assert buffer["obs"]["robot"]["qpos"].shape == (4, 100, 7)
        assert buffer["obs"]["robot"]["qvel"].shape == (4, 100, 7)
        assert buffer["obs"]["robot"]["qf"].shape == (4, 100, 7)

        # Check actions and rewards
        assert buffer["actions"].shape == (4, 100, 7)
        assert buffer["rewards"].shape == (4, 100)
        assert buffer["segment_accepted"].shape == (4, 100)
        assert not buffer["segment_accepted"].any()
        assert (buffer["segment_attempt_id"] == -1).all()
        assert (buffer["continuity_id"] == -1).all()

    def test_disabled_sensor_acquisition_does_not_allocate_image_buffers(self):
        """The shared online-data buffer follows the sensor acquisition switch."""
        config = {
            "enable_sensor": False,
            "sensor": [{"uid": "camera", "width": 640, "height": 480}],
            "env": {},
        }

        buffer = init_rollout_buffer_from_config(
            config=config,
            max_episode_steps=2,
            batch_size=1,
            state_dim=7,
            device="cpu",
        )

        assert "sensor" not in buffer["obs"]

    def test_extra_observation_with_shape_tuple(self):
        """Test that extra observations with shape tuple are added correctly."""
        config = {
            "sensor": [],
            "env": {
                "observations": {
                    "extra_position": {
                        "mode": "add",
                        "extra": {"shape": (3,)},
                    }
                }
            },
        }

        buffer = init_rollout_buffer_from_config(
            config=config,
            max_episode_steps=100,
            batch_size=4,
            state_dim=7,
            device="cpu",
        )

        assert "extra_position" in buffer["obs"]
        assert buffer["obs"]["extra_position"].shape == (4, 100, 3)
        assert buffer["obs"]["extra_position"].dtype == torch.float32

    def test_extra_observation_with_shape_list(self):
        """Test that extra observations with shape list are added correctly."""
        config = {
            "sensor": [],
            "env": {
                "observations": {
                    "extra_pose": {
                        "mode": "add",
                        "extra": {"shape": [7]},
                    }
                }
            },
        }

        buffer = init_rollout_buffer_from_config(
            config=config,
            max_episode_steps=100,
            batch_size=4,
            state_dim=7,
            device="cpu",
        )

        assert "extra_pose" in buffer["obs"]
        assert buffer["obs"]["extra_pose"].shape == (4, 100, 7)

    def test_extra_observation_multidimensional_shape(self):
        """Test that extra observations with multi-dimensional shape work."""
        config = {
            "sensor": [],
            "env": {
                "observations": {
                    "extra_image": {
                        "mode": "add",
                        "extra": {"shape": (64, 64, 3)},
                    }
                }
            },
        }

        buffer = init_rollout_buffer_from_config(
            config=config,
            max_episode_steps=100,
            batch_size=4,
            state_dim=7,
            device="cpu",
        )

        assert "extra_image" in buffer["obs"]
        assert buffer["obs"]["extra_image"].shape == (4, 100, 64, 64, 3)

    def test_multiple_extra_observations(self):
        """Test that multiple extra observations are all added correctly."""
        config = {
            "sensor": [],
            "env": {
                "observations": {
                    "extra_pos": {
                        "mode": "add",
                        "extra": {"shape": [3]},
                    },
                    "extra_vel": {
                        "mode": "add",
                        "extra": {"shape": [6]},
                    },
                }
            },
        }

        buffer = init_rollout_buffer_from_config(
            config=config,
            max_episode_steps=50,
            batch_size=2,
            state_dim=7,
            device="cpu",
        )

        assert "extra_pos" in buffer["obs"]
        assert "extra_vel" in buffer["obs"]
        assert buffer["obs"]["extra_pos"].shape == (2, 50, 3)
        assert buffer["obs"]["extra_vel"].shape == (2, 50, 6)

    def test_modify_mode_observation_ignored(self):
        """Test that observations in 'modify' mode are not added as extra observations."""
        config = {
            "sensor": [],
            "env": {
                "observations": {
                    "modified_obs": {
                        "mode": "modify",
                        "extra": {"shape": [5]},
                    }
                }
            },
        }

        buffer = init_rollout_buffer_from_config(
            config=config,
            max_episode_steps=100,
            batch_size=4,
            state_dim=7,
            device="cpu",
        )

        # modified_obs should NOT be in the buffer since mode is 'modify'
        assert "modified_obs" not in buffer["obs"]

    def test_extra_observation_without_shape_ignored(self):
        """Test that extra observations without shape are ignored."""
        config = {
            "sensor": [],
            "env": {
                "observations": {
                    "obs_no_shape": {
                        "mode": "add",
                        "extra": {"other_key": "value"},
                    }
                }
            },
        }

        buffer = init_rollout_buffer_from_config(
            config=config,
            max_episode_steps=100,
            batch_size=4,
            state_dim=7,
            device="cpu",
        )

        # obs_no_shape should NOT be in the buffer since no shape is provided
        assert "obs_no_shape" not in buffer["obs"]

    def test_extra_observation_with_nested_name(self):
        """Test that extra observations with nested names (using '/') are handled."""
        config = {
            "sensor": [],
            "env": {
                "observations": {
                    "custom/group1/value": {
                        "mode": "add",
                        "extra": {"shape": [4]},
                    }
                }
            },
        }

        buffer = init_rollout_buffer_from_config(
            config=config,
            max_episode_steps=100,
            batch_size=4,
            state_dim=7,
            device="cpu",
        )

        # Nested name should be handled by assign_data_to_dict
        assert "custom" in buffer["obs"]
        assert "group1" in buffer["obs"]["custom"]
        assert "value" in buffer["obs"]["custom"]["group1"]
        assert buffer["obs"]["custom"]["group1"]["value"].shape == (4, 100, 4)


def test_merge_args_with_gym_config_overrides_max_episodes():
    """Test that CLI max_episodes overrides the gym config value."""
    args = argparse.Namespace(
        num_envs=1,
        device="cpu",
        headless=False,
        renderer="auto",
        physics="default",
        gpu_id=0,
        arena_space=5.0,
        max_episodes=12,
    )
    gym_config = {"max_episodes": 3, "id": "Dummy-v0", "physics": "default"}

    merged_config = merge_args_with_gym_config(args, gym_config)

    assert merged_config["max_episodes"] == 12
    assert gym_config["max_episodes"] == 3


def test_merge_args_with_gym_config_keeps_default_max_episodes():
    """Test that gym config max_episodes is preserved when CLI omits it."""
    args = argparse.Namespace(
        num_envs=1,
        device="cpu",
        headless=False,
        renderer="auto",
        physics="default",
        gpu_id=0,
        arena_space=5.0,
        max_episodes=None,
    )
    gym_config = {"max_episodes": 3, "id": "Dummy-v0", "physics": "default"}

    merged_config = merge_args_with_gym_config(args, gym_config)

    assert merged_config["max_episodes"] == 3


def test_merge_args_with_gym_config_enables_headless_viser():
    """The --viser options are translated into simulation configuration."""
    args = argparse.Namespace(
        num_envs=4,
        device="cpu",
        headless=False,
        renderer=None,
        gpu_id=0,
        arena_space=5.0,
        max_episodes=None,
        viser=True,
        viser_host="0.0.0.0",
        viser_port=9000,
        viser_fps=12.5,
        viser_image_fps=1.5,
        viser_soft_body_fps=4.0,
        viser_env_ids=[1, 3],
    )

    merged_config = merge_args_with_gym_config(
        args, {"id": "Dummy-v0", "physics": "default"}
    )

    assert merged_config["headless"] is True
    assert merged_config["visualization"] == {
        "backend": "viser",
        "scene_fps": 12.5,
        "sensor_image_fps": 1.5,
        "soft_body_fps": 4.0,
        "env_ids": [1, 3],
        "allow_commands": True,
        "viser_server": {"host": "0.0.0.0", "port": 9000},
    }


def test_merge_args_with_gym_config_accepts_all_viser_environments():
    """The all selector is preserved as an unbounded environment selection."""
    args = argparse.Namespace(
        num_envs=1024,
        device="cpu",
        headless=False,
        renderer=None,
        gpu_id=0,
        arena_space=5.0,
        max_episodes=None,
        viser=True,
        viser_host="127.0.0.1",
        viser_port=8080,
        viser_fps=15.0,
        viser_image_fps=2.0,
        viser_soft_body_fps=5.0,
        viser_env_ids=["all"],
    )

    merged_config = merge_args_with_gym_config(
        args, {"id": "Dummy-v0", "physics": "default"}
    )

    assert merged_config["visualization"]["env_ids"] is None


def test_launcher_preserves_gym_renderer_when_cli_omits_override():
    """A required gym config supplies the renderer unless CLI overrides it."""
    parser = argparse.ArgumentParser()
    add_env_launcher_args_to_parser(parser, require_gym_config=True)

    args = parser.parse_args(["--gym_config", "gym_config.yaml"])
    gym_config = {
        "id": "Dummy-v0",
        "physics": "default",
        "render_cfg": {"renderer": "rt"},
    }
    merged_config = merge_args_with_gym_config(args, gym_config)

    assert args.renderer is None
    assert "renderer" not in merged_config
    assert merged_config["render_cfg"]["renderer"] == "rt"


def test_launcher_seed_overrides_gym_config() -> None:
    """The common launcher exposes an explicit task-environment seed override."""
    parser = argparse.ArgumentParser()
    add_env_launcher_args_to_parser(parser, require_gym_config=True)

    args = parser.parse_args(["--gym_config", "gym_config.yaml", "--seed", "1234"])
    merged_config = merge_args_with_gym_config(args, {"physics": "default", "seed": 99})

    assert merged_config["seed"] == 1234


def test_launcher_preserves_config_seed_without_override() -> None:
    """Omitting ``--seed`` keeps the value declared by the task config."""
    parser = argparse.ArgumentParser()
    add_env_launcher_args_to_parser(parser, require_gym_config=True)

    args = parser.parse_args(["--gym_config", "gym_config.yaml"])
    merged_config = merge_args_with_gym_config(args, {"physics": "default", "seed": 99})

    assert merged_config["seed"] == 99


def test_env_launcher_includes_viser_arguments():
    """The common environment launcher registers Viser options by default."""
    parser = argparse.ArgumentParser()
    add_env_launcher_args_to_parser(parser)

    args = parser.parse_args(
        [
            "--viser",
            "--viser-host",
            "0.0.0.0",
            "--viser-port",
            "9000",
            "--viser-fps",
            "12.5",
            "--viser-image-fps",
            "1.5",
            "--viser-soft-body-fps",
            "4.0",
            "--viser-env-ids",
            "1",
            "3",
        ]
    )

    assert args.viser is True
    assert not hasattr(args, "viser_gizmo")
    assert args.viser_host == "0.0.0.0"
    assert args.viser_port == 9000
    assert args.viser_fps == 12.5
    assert args.viser_image_fps == 1.5
    assert args.viser_soft_body_fps == 4.0
    assert args.viser_env_ids == [1, 3]


def test_viser_launcher_flag_implies_headless_viser_commands():
    parser = argparse.ArgumentParser()
    add_env_launcher_args_to_parser(parser)

    args = parser.parse_args(["--viser"])
    merged_config = merge_args_with_gym_config(
        args, {"id": "Dummy-v0", "physics": "default"}
    )

    assert merged_config["headless"] is True
    assert merged_config["visualization"]["backend"] == "viser"
    assert merged_config["visualization"]["allow_commands"] is True


@pytest.mark.parametrize("allow_commands", [False, True])
def test_viser_launcher_preserves_explicit_command_policy(allow_commands):
    parser = argparse.ArgumentParser()
    add_env_launcher_args_to_parser(parser)
    config = {
        "id": "Dummy-v0",
        "physics": "default",
        "visualization": {"allow_commands": allow_commands},
    }
    original = deepcopy(config)

    merged = merge_args_with_gym_config(parser.parse_args(["--viser"]), config)

    assert merged["visualization"]["backend"] == "viser"
    assert merged["visualization"]["allow_commands"] is allow_commands
    assert config == original


def test_sensor_and_extra_obs_together():
    """Test that both sensors and extra observations work together."""
    config = {
        "sensor": [
            {
                "uid": "camera",
                "width": 320,
                "height": 240,
                "enable_mask": True,
            }
        ],
        "env": {
            "observations": {
                "extra_vec": {
                    "mode": "add",
                    "extra": {"shape": [10]},
                }
            }
        },
    }

    buffer = init_rollout_buffer_from_config(
        config=config,
        max_episode_steps=100,
        batch_size=4,
        state_dim=7,
        device="cpu",
    )

    # Check sensor is present
    assert "sensor" in buffer["obs"]
    assert "camera" in buffer["obs"]["sensor"]
    assert buffer["obs"]["sensor"]["camera"]["color"].shape == (4, 100, 240, 320, 4)
    assert buffer["obs"]["sensor"]["camera"]["mask"].shape == (4, 100, 240, 320)

    # Check extra obs is present
    assert "extra_vec" in buffer["obs"]
    assert buffer["obs"]["extra_vec"].shape == (4, 100, 10)


def test_different_batch_sizes():
    """Test that batch_size correctly affects extra observations."""
    config = {
        "sensor": [],
        "env": {
            "observations": {
                "extra_data": {
                    "mode": "add",
                    "extra": {"shape": [5]},
                }
            }
        },
    }

    buffer = init_rollout_buffer_from_config(
        config=config,
        max_episode_steps=50,
        batch_size=8,
        state_dim=7,
        device="cpu",
    )

    assert buffer["obs"]["extra_data"].shape == (8, 50, 5)


def test_different_max_episode_steps():
    """Test that max_episode_steps correctly affects extra observations."""
    config = {
        "sensor": [],
        "env": {
            "observations": {
                "extra_data": {
                    "mode": "add",
                    "extra": {"shape": [2]},
                }
            }
        },
    }

    buffer = init_rollout_buffer_from_config(
        config=config,
        max_episode_steps=200,
        batch_size=4,
        state_dim=7,
        device="cpu",
    )

    assert buffer["obs"]["extra_data"].shape == (4, 200, 2)


class TestConfigToCfgFromFile:
    @pytest.mark.parametrize("value", (True, False))
    def test_config_to_cfg_forwards_ignore_terminations(self, value: bool) -> None:
        """The explicit environment field reaches the public typed config."""
        config = {
            "id": "EmbodiedEnv-v1",
            "physics": "default",
            "env": {"ignore_terminations": value},
            "robot": {"uid": "ConfigOnly"},
        }

        assert config_to_cfg(config).ignore_terminations is value

    def test_config_to_cfg_preserves_default_terminations(self) -> None:
        """Omitting the field retains the environment's termination default."""
        config = {
            "id": "EmbodiedEnv-v1",
            "physics": "default",
            "env": {},
            "robot": {"uid": "ConfigOnly"},
        }

        assert config_to_cfg(config).ignore_terminations is False

    @pytest.mark.parametrize("value", ("false", 0, 1, None))
    def test_config_to_cfg_rejects_non_boolean_termination_flag(
        self, value: object
    ) -> None:
        """Configuration mistakes cannot silently disable terminations."""
        config = {
            "id": "EmbodiedEnv-v1",
            "physics": "default",
            "env": {"ignore_terminations": value},
            "robot": {"uid": "ConfigOnly"},
        }

        with pytest.raises(TypeError, match="ignore_terminations must be a bool"):
            config_to_cfg(config)

    @pytest.mark.parametrize("extension", ["json", "yaml"])
    def test_gym_config_forwards_render_bounce_limits(
        self, tmp_path: Path, extension: str
    ) -> None:
        """File-defined path budgets reach the native WorldConfig through the loader."""
        import dexsim

        config = {
            "id": "EmbodiedEnv-v1",
            "physics": "default",
            "env": {},
            "robot": {"uid": "TestRobot"},
            "render_cfg": {
                "renderer": "fast-rt",
                "min_bounces": 1,
                "max_bounces": 4,
            },
        }
        config_path = tmp_path / f"gym_config.{extension}"
        save_config(config_path, config)
        cfg = config_to_cfg(
            load_config(config_path), manager_modules=DEFAULT_MANAGER_MODULES
        )
        world_config = dexsim.WorldConfig()

        cfg.sim_cfg.render_cfg.apply_to_dexsim_config(world_config)

        assert world_config.raytrace_config.min_bounces == 1
        assert world_config.raytrace_config.max_bounces == 4

    @pytest.mark.parametrize("extension", ["json", "yaml"])
    @pytest.mark.parametrize(
        "limits",
        [
            {"min_bounces": "1", "max_bounces": 4},
            {"min_bounces": 1, "max_bounces": True},
            {"min_bounces": 4, "max_bounces": 1},
        ],
    )
    def test_gym_config_rejects_invalid_render_bounce_limits(
        self, tmp_path: Path, extension: str, limits: dict[str, object]
    ) -> None:
        """Malformed file values fail at rendering decoding instead of coercion."""
        config = {
            "id": "EmbodiedEnv-v1",
            "physics": "default",
            "env": {},
            "robot": {"uid": "TestRobot"},
            "render_cfg": limits,
        }
        config_path = tmp_path / f"gym_config.{extension}"
        save_config(config_path, config)

        with pytest.raises(ValueError, match="bounces"):
            config_to_cfg(
                load_config(config_path), manager_modules=DEFAULT_MANAGER_MODULES
            )

    @staticmethod
    def _minimal_gym_config() -> dict[str, object]:
        """Return a minimal config that reaches the generic parser."""
        return {
            "id": "GymUtilsConfiguredPick-v1",
            "environment": {"component": "env.yaml"},
            "task_program": {
                "program": "program.yaml",
                "integration": "integration.yaml",
                "execution_policy": "policy.yaml",
            },
            "embodiment": {"component": "embodiment.yaml"},
        }

    @staticmethod
    def _task_program_payload() -> dict[str, object]:
        """Return one minimal strict Task Program payload."""
        return {
            "program_id": "configured_pick",
            "targets": {},
            "program": {
                "kind": "invoke",
                "call": {"kind": "pick", "object": "cube"},
            },
        }

    @staticmethod
    def _environment_component_payload() -> dict[str, object]:
        """Return one reusable physical environment component."""
        simulation = load_config(_CUBE_ENVIRONMENT_PATH)["simulation"]
        return {
            "environment_id": "configured_pick",
            "physics": "default",
            "max_episodes": 5,
            "max_episode_steps": 1200,
            "simulation": simulation,
            "env": {},
        }

    @classmethod
    def _write_deployment(
        cls,
        directory: Path,
        *,
        include_program: bool = True,
        include_integration: bool = True,
    ) -> Path:
        """Write one test-owned component deployment."""
        directory.mkdir(parents=True, exist_ok=True)
        if include_program:
            save_config(directory / "program.yaml", cls._task_program_payload())
        if include_integration:
            integration = load_config(_CUBE_INTEGRATION_PATH)
            integration["program_id"] = "configured_pick"
            save_config(
                directory / "integration.yaml",
                integration,
            )
        save_config(directory / "policy.yaml", load_config(_CUBE_POLICY_PATH))
        save_config(
            directory / "embodiment.yaml",
            load_config(_CUBE_EMBODIMENT_PATH),
        )
        save_config(directory / "env.yaml", cls._environment_component_payload())
        return directory

    def test_robot_class_type_preserves_ur_variant(self):
        config = {
            "id": "EmbodiedEnv-v1",
            "physics": "default",
            "env": {},
            "robot": {
                "class_type": "URRobot",
                "robot_type": "ur5",
                "uid": "TestUR5",
            },
        }

        cfg = config_to_cfg(config, manager_modules=DEFAULT_MANAGER_MODULES)

        assert isinstance(cfg.robot, URRobotCfg)
        assert cfg.robot.robot_type == "ur5"
        assert cfg.robot.uid == "TestUR5"
        assert cfg.robot.solver_cfg["arm"].ur_type == "ur5"
        assert config["robot"] == {
            "class_type": "URRobot",
            "robot_type": "ur5",
            "uid": "TestUR5",
        }

    def test_handwritten_config_composes_embodiment_without_task_program(
        self,
        tmp_path,
    ) -> None:
        """Physical embodiment reuse is independent of Task Program."""
        save_config(
            tmp_path / "embodiment.yaml",
            {
                "embodiment_id": "test_ur5",
                "simulation": {
                    "class_type": "URRobot",
                    "robot_type": "ur5",
                    "uid": "TestUR5",
                },
                "sensor": [],
            },
        )
        config = {
            "id": "EmbodiedEnv-v1",
            "physics": "default",
            "env": {},
            "embodiment": {
                "component": "embodiment.yaml",
                "overrides": {"uid": "OverriddenUR5"},
            },
        }
        original = deepcopy(config)

        cfg = config_to_cfg(
            config,
            manager_modules=DEFAULT_MANAGER_MODULES,
            source_path=tmp_path / "env.yaml",
        )

        assert isinstance(cfg.robot, URRobotCfg)
        assert cfg.robot.robot_type == "ur5"
        assert cfg.robot.uid == "OverriddenUR5"
        assert cfg.sensor == []
        assert cfg.task_program is None
        assert config == original

    def test_handwritten_config_composes_environment_without_task_program(
        self,
        tmp_path,
    ) -> None:
        """Physical environment reuse is independent of Task Program."""
        self._write_deployment(tmp_path)
        config = {
            "id": "EmbodiedEnv-v1",
            "environment": {"component": "env.yaml"},
            "embodiment": {"component": "embodiment.yaml"},
        }

        cfg = config_to_cfg(
            config,
            manager_modules=DEFAULT_MANAGER_MODULES,
            source_path=tmp_path / "task.handwritten.yaml",
        )

        assert cfg.max_episode_steps == 1200
        assert [rigid.uid for rigid in cfg.rigid_object] == ["cube"]
        assert cfg.task_program is None

    def test_removed_task_component_selector_fails_closed(self) -> None:
        """The former mixed-ownership component cannot be silently ignored."""
        config = {
            "id": "EmbodiedEnv-v1",
            "task": {"component": "task.yaml"},
            "env": {},
            "robot": {"uid": "TestRobot"},
        }

        with pytest.raises(ValueError, match="task.component has been removed"):
            config_to_cfg(config, manager_modules=DEFAULT_MANAGER_MODULES)

    @pytest.mark.parametrize("field_name", ("robot", "sensor"))
    def test_handwritten_config_rejects_mixed_embodiment_ownership(
        self,
        tmp_path,
        field_name: str,
    ) -> None:
        """Inline and component-owned physical fields cannot conflict."""
        save_config(
            tmp_path / "embodiment.yaml",
            {
                "embodiment_id": "test_robot",
                "simulation": {"uid": "TestRobot"},
                "sensor": [],
            },
        )
        config = {
            "id": "EmbodiedEnv-v1",
            "physics": "default",
            "env": {},
            "embodiment": {"component": "embodiment.yaml"},
            field_name: {} if field_name == "robot" else [],
        }

        with pytest.raises(ValueError, match="embodiment.component owns"):
            config_to_cfg(
                config,
                manager_modules=DEFAULT_MANAGER_MODULES,
                source_path=tmp_path / "env.yaml",
            )

    def test_handwritten_config_composes_scene_without_task_program(
        self,
        tmp_path,
    ) -> None:
        """A handwritten task may also select a reusable physical scene."""
        save_config(
            tmp_path / "scene.yaml",
            {
                "scene_id": "empty_lit_scene",
                "simulation": {"light": {"direct": []}},
            },
        )
        config = {
            "id": "EmbodiedEnv-v1",
            "physics": "default",
            "env": {},
            "robot": {"uid": "TestRobot"},
            "scene": {"component": "scene.yaml"},
        }

        cfg = config_to_cfg(
            config,
            manager_modules=DEFAULT_MANAGER_MODULES,
            source_path=tmp_path / "env.yaml",
        )

        assert cfg.robot.uid == "TestRobot"
        assert cfg.light.direct == []
        assert cfg.task_program is None

    def test_handwritten_config_rejects_mixed_scene_ownership(
        self,
        tmp_path,
    ) -> None:
        """A scene component cannot silently replace an inline scene field."""
        save_config(
            tmp_path / "scene.yaml",
            {
                "scene_id": "component_scene",
                "simulation": {"light": {"direct": []}},
            },
        )
        config = {
            "id": "EmbodiedEnv-v1",
            "env": {},
            "robot": {"uid": "TestRobot"},
            "scene": {"component": "scene.yaml"},
            "light": {"direct": []},
        }

        with pytest.raises(ValueError, match="scene.component fields"):
            config_to_cfg(
                config,
                manager_modules=DEFAULT_MANAGER_MODULES,
                source_path=tmp_path / "env.yaml",
            )

    def test_deployment_resolves_components_from_its_own_directory(
        self,
        tmp_path,
    ) -> None:
        """All task-deployment component paths share one relative base."""
        deployment_dir = self._write_deployment(tmp_path / "deployment")
        gym_dir = tmp_path / "gym"
        gym_dir.mkdir()
        config = self._minimal_gym_config()
        config["environment"] = {"component": "../deployment/env.yaml"}
        task_program = config["task_program"]
        assert type(task_program) is dict
        for field_name in ("program", "integration", "execution_policy"):
            task_program[field_name] = f"../deployment/{task_program[field_name]}"
        config["embodiment"] = {"component": "../deployment/embodiment.yaml"}

        cfg = config_to_cfg(
            config,
            manager_modules=DEFAULT_MANAGER_MODULES,
            source_path=gym_dir / "task.ur5.yaml",
        )

        assert deployment_dir.is_dir()
        assert cfg.task_program.program_id == "configured_pick"
        assert cfg.task_program.integration.scene_registry == CUBE_SCENE_REGISTRY_ID
        assert cfg.max_episode_steps == 1200

    def test_deployment_resolves_packaged_components_despite_cwd_shadows(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """All five selections use the imported SDK from an external deployment."""
        cwd = tmp_path / "cwd"
        owner = tmp_path / "external_deployment"
        cwd.mkdir()
        owner.mkdir()
        config = self._minimal_gym_config()
        config["id"] = "PackagedPrefixComposition-v1"
        references = {
            "environment": _CUBE_ENVIRONMENT_PATH,
            "embodiment": _CUBE_EMBODIMENT_PATH,
            "program": _CUBE_TASK_PROGRAM_DIR / "program.yaml",
            "integration": _CUBE_INTEGRATION_PATH,
            "execution_policy": _CUBE_POLICY_PATH,
        }
        for field, target in references.items():
            reference = target.relative_to(
                _REPOSITORY_ROOT / "extensions/src"
            ).as_posix()
            shadow = cwd / reference
            shadow.parent.mkdir(parents=True, exist_ok=True)
            shadow.write_text("shadow: true\n")
            if field in ("environment", "embodiment"):
                config[field]["component"] = reference
            else:
                config["task_program"][field] = reference
        original = deepcopy(config)
        monkeypatch.chdir(cwd)

        cfg = config_to_cfg(config, source_path=owner / "deployment.yaml")

        assert config == original
        assert cfg.task_program.program_id == "repeated_cube_pick_place"
        assert cfg.task_program.integration.scene_registry == CUBE_SCENE_REGISTRY_ID
        assert cfg.robot.uid == load_config(_CUBE_EMBODIMENT_PATH)["simulation"]["uid"]

    def test_owner_relative_components_ignore_cwd_namesakes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Ordinary references keep their source-file base despite CWD files."""
        owner = self._write_deployment(tmp_path / "owner")
        cwd = tmp_path / "cwd"
        cwd.mkdir()
        for name in (
            "env.yaml",
            "embodiment.yaml",
            "program.yaml",
            "integration.yaml",
            "policy.yaml",
        ):
            (cwd / name).write_text("shadow: true\n")
        config = self._minimal_gym_config()
        config["id"] = "OwnerRelativeComposition-v1"
        monkeypatch.chdir(cwd)

        cfg = config_to_cfg(config, source_path=owner / "deployment.yaml")

        assert cfg.task_program.program_id == "configured_pick"
        assert cfg.max_episode_steps == 1200

    def test_launcher_returns_environment_component_runtime_values(
        self,
        tmp_path,
    ) -> None:
        """Expansion and launcher overrides affect one instance of a registered task."""
        self._write_deployment(tmp_path)
        gym_path = tmp_path / "task.ur5.yaml"
        deployment = self._minimal_gym_config()
        deployment["expansion"] = {"runtime": {"max_episode_steps": 1800}}
        save_config(gym_path, deployment)
        action_path = tmp_path / "action.yaml"
        save_config(action_path, {"control_mode": "position"})
        args = argparse.Namespace(
            gym_config=str(gym_path),
            num_envs=1,
            device="cpu",
            headless=True,
            renderer=None,
            gpu_id=0,
            arena_space=2.0,
            max_episodes=None,
            filter_visual_rand=False,
            filter_dataset_saving=False,
            preview=False,
            action_config=str(action_path),
        )

        cfg, gym_config, make_kwargs = build_env_cfg_from_args(args)
        nominal = config_to_cfg(deployment, source_path=gym_path)

        assert gym_config["max_episodes"] == 5
        assert gym_config["env"] == {}
        assert "environment" not in gym_config
        assert (
            gymnasium.spec(deployment["id"]).max_episode_steps
            == nominal.max_episode_steps
            == 1200
        )
        assert (
            gym_config["max_episode_steps"]
            == cfg.max_episode_steps
            == make_kwargs["max_episode_steps"]
            == 1800
        )
        assert make_kwargs["action_config"]["control_mode"] == "position"
        assert "max_episode_steps" not in make_kwargs["action_config"]

        modified, _, modified_kwargs = build_env_cfg_from_args(
            args,
            gym_config_modifier=lambda config: config.update(max_episode_steps=1500),
        )
        assert (
            modified.max_episode_steps == modified_kwargs["max_episode_steps"] == 1500
        )

        deployment["expansion"] = {"runtime": {"max_episode_steps": False}}
        save_config(gym_path, deployment)
        with pytest.raises(ValueError, match="max_episode_steps"):
            build_env_cfg_from_args(args)

    def test_environment_component_rejects_separate_scene(self, tmp_path) -> None:
        """A deployment cannot select two owners for its physical scene."""
        self._write_deployment(tmp_path)
        save_config(
            tmp_path / "scene.yaml",
            {
                "scene_id": "duplicate_scene",
                "simulation": {"light": {"direct": []}},
            },
        )
        config = self._minimal_gym_config()
        config["scene"] = {"component": "scene.yaml"}

        with pytest.raises(ValueError, match="environment.component owns"):
            config_to_cfg(
                config,
                manager_modules=DEFAULT_MANAGER_MODULES,
                source_path=tmp_path / "task.ur5.yaml",
            )

    def test_environment_and_deployment_have_one_env_owner(self, tmp_path) -> None:
        from embodichain.lab.gym.utils.composition import resolve_gym_components

        component = self._environment_component_payload()
        deployment = {
            "id": "Test-v1",
            "environment": {"component": "env.yaml"},
            "env": {"extensions": {"custom": {"n": 2}}},
        }
        path = tmp_path / "env.yaml"
        save_config(path, component)
        with pytest.raises(ValueError, match="must not also appear"):
            resolve_gym_components(deployment, base_dir=tmp_path)
        component.pop("env")
        save_config(path, component)
        resolved = resolve_gym_components(deployment, base_dir=tmp_path).config
        assert resolved["physics"] == "default"
        assert resolved["env"] == deployment["env"]
        deployment.pop("env")
        with pytest.raises(ValueError, match="missing required fields.*env"):
            resolve_gym_components(deployment, base_dir=tmp_path)

    def test_environment_component_requires_physics_backend(self, tmp_path) -> None:
        """A reusable physical environment owns one explicit backend."""
        self._write_deployment(tmp_path)
        environment_path = tmp_path / "env.yaml"
        environment = load_config(environment_path)
        environment.pop("physics")
        save_config(environment_path, environment)

        with pytest.raises(ValueError, match="missing required fields.*physics"):
            config_to_cfg(
                self._minimal_gym_config(),
                manager_modules=DEFAULT_MANAGER_MODULES,
                source_path=tmp_path / "task.ur5.yaml",
            )

    def test_environment_component_builds_declared_newton_config(
        self,
        tmp_path,
    ) -> None:
        """A Newton environment component owns its matching world settings."""
        self._write_deployment(tmp_path)
        environment_path = tmp_path / "env.yaml"
        environment = load_config(environment_path)
        environment["physics"] = "newton"
        environment["physics_config"] = {"num_substeps": 2}
        environment["enable_ground_plane"] = False
        save_config(environment_path, environment)

        cfg = config_to_cfg(
            self._minimal_gym_config(),
            manager_modules=DEFAULT_MANAGER_MODULES,
            source_path=tmp_path / "task.ur5.yaml",
        )

        assert isinstance(cfg.sim_cfg.physics_cfg, NewtonPhysicsCfg)
        assert cfg.sim_cfg.physics_cfg.num_substeps == 2
        assert cfg.sim_cfg.enable_ground_plane is False

    def test_environment_component_owns_ground_declaration(self, tmp_path) -> None:
        """A deployment cannot re-enable physical ground owned by its component."""
        self._write_deployment(tmp_path)
        environment_path = tmp_path / "env.yaml"
        environment = load_config(environment_path)
        environment["enable_ground_plane"] = False
        save_config(environment_path, environment)
        config = self._minimal_gym_config()
        config["enable_ground_plane"] = True
        with pytest.raises(ValueError, match="environment.component"):
            config_to_cfg(
                config,
                manager_modules=DEFAULT_MANAGER_MODULES,
                source_path=tmp_path / "task.ur5.yaml",
            )

    @pytest.mark.parametrize(
        ("field_name", "value"),
        (("physics", "newton"), ("physics_config", {"num_substeps": 2})),
    )
    def test_environment_component_owns_physics_configuration(
        self,
        tmp_path,
        field_name: str,
        value: object,
    ) -> None:
        """A deployment cannot override its environment's backend or settings."""
        self._write_deployment(tmp_path)
        config = self._minimal_gym_config()
        config[field_name] = value

        with pytest.raises(ValueError, match="owns physics and physics_config"):
            config_to_cfg(
                config,
                manager_modules=DEFAULT_MANAGER_MODULES,
                source_path=tmp_path / "task.ur5.yaml",
            )

    def test_scene_binding_rejects_unknown_physical_entity(self, tmp_path) -> None:
        """Semantic roots must bind an entity declared by the physical scene."""
        self._write_deployment(tmp_path)
        integration_path = tmp_path / "integration.yaml"
        integration = load_config(integration_path)
        integration["scene_binding"]["rigid_objects"][0][
            "simulation_uid"
        ] = "missing_cube"
        save_config(integration_path, integration)

        with pytest.raises(ValueError, match="missing_cube.*physical environment"):
            config_to_cfg(
                self._minimal_gym_config(),
                manager_modules=DEFAULT_MANAGER_MODULES,
                source_path=tmp_path / "task.ur5.yaml",
            )

    @classmethod
    def _write_rigidized_articulation_deployment(
        cls,
        directory: Path,
        *,
        physical_category: str,
    ) -> None:
        """Write one deployment with a category-sensitive articulation object."""
        cls._write_deployment(directory)
        integration_path = directory / "integration.yaml"
        integration = load_config(integration_path)
        integration["scene_binding"]["rigid_objects"] = []
        integration["scene_binding"]["rigidized_articulations"] = [
            {
                "entity_id": "cube",
                "simulation_uid": "cube",
                "locked_qpos": {"top_turn": 0.0},
                "affordances": [
                    {
                        "kind": "antipodal_grasp",
                        "entity_id": "cube_grasp",
                        "grasp_link": "lower_two_layers",
                    }
                ],
            }
        ]
        save_config(integration_path, integration)

        environment_path = directory / "env.yaml"
        environment = load_config(environment_path)
        simulation = environment["simulation"]
        cube_config = deepcopy(simulation["rigid_object"][0])
        simulation["rigid_object"] = []
        simulation["background"] = []
        simulation["articulation"] = []
        if physical_category == "articulation":
            simulation["articulation"] = [
                {
                    "uid": "cube",
                    "fpath": "Drawer/model_split_links_with_inertials.urdf",
                    "init_qpos": [0.0],
                    "root_props": {"fixed_base": False},
                }
            ]
        elif physical_category == "rigid_object":
            simulation["rigid_object"] = [cube_config]
        elif physical_category == "background":
            simulation["background"] = [cube_config]
        else:
            raise AssertionError(f"Unknown physical category {physical_category!r}.")
        save_config(environment_path, environment)

    @pytest.mark.parametrize("physical_category", ("rigid_object", "background"))
    def test_rigidized_articulation_binding_rejects_non_articulation_physical_entity(
        self,
        tmp_path,
        physical_category: str,
    ) -> None:
        self._write_rigidized_articulation_deployment(
            tmp_path,
            physical_category=physical_category,
        )

        with pytest.raises(
            ValueError,
            match="rigidized_articulations.*cube.*physical environment",
        ):
            config_to_cfg(
                self._minimal_gym_config(),
                manager_modules=DEFAULT_MANAGER_MODULES,
                source_path=tmp_path / "task.ur5.yaml",
            )

    def test_rigidized_articulation_binding_accepts_physical_articulation(
        self,
        tmp_path,
    ) -> None:
        self._write_rigidized_articulation_deployment(
            tmp_path,
            physical_category="articulation",
        )
        config = self._minimal_gym_config()
        config["id"] = "TaskProgramRigidizedArticulationPhysical-v1"

        cfg = config_to_cfg(
            config,
            manager_modules=DEFAULT_MANAGER_MODULES,
            source_path=tmp_path / "task.ur5.yaml",
        )

        assert [articulation.uid for articulation in cfg.articulation] == ["cube"]

    @pytest.mark.parametrize(
        "task_name",
        (
            "blocks_ranking_rgb",
            "blocks_ranking_size",
            "match_object_container",
            "place_object_drawer",
            "stack_blocks_two",
            "stack_cups",
        ),
    )
    def test_official_tableware_config_uses_shared_embodiment(
        self,
        task_name: str,
    ) -> None:
        """CobotMagic task solutions reuse one component with bounded placement tuning."""
        filename = (
            "task.cobotmagic.yaml"
            if task_name in {"blocks_ranking_rgb", "stack_blocks_two"}
            else "env.json"
        )
        config_path = _TABLEWARE_CONFIG_ROOT / task_name / filename
        config = load_config(config_path)

        assert (
            config["embodiment"]["component"]
            == "../../../../components/embodiments/cobotmagic.yaml"
        )
        expected_overrides = (
            {"init_pos": [-0.055, 0.3, 0.9]} if task_name == "stack_blocks_two" else {}
        )
        assert config["embodiment"].get("overrides", {}) == expected_overrides
        assert "robot" not in config
        assert "sensor" not in config

        cfg = config_to_cfg(
            config,
            manager_modules=DEFAULT_MANAGER_MODULES,
            source_path=config_path,
        )

        assert cfg.robot.uid == "CobotMagic"
        if "init_pos" in expected_overrides:
            assert cfg.robot.init_pos == pytest.approx(expected_overrides["init_pos"])
        assert [sensor.uid for sensor in cfg.sensor] == ["cam_high"]
        assert [sensor.uid for sensor in [*cfg.sensor, *cfg.robot.sensors]] == [
            "cam_high",
            "cam_right_wrist",
            "cam_left_wrist",
        ]
        assert all(
            type(sensor) is CameraCfg for sensor in [*cfg.sensor, *cfg.robot.sensors]
        )

    def test_official_tableware_config_can_disable_shared_embodiment_sensors(
        self,
    ) -> None:
        """A deployment can keep the shared sensor declaration unused."""
        config_path = (
            _TABLEWARE_CONFIG_ROOT / "blocks_ranking_rgb" / "task.cobotmagic.yaml"
        )
        config = load_config(config_path)
        config["enable_sensor"] = False

        cfg = config_to_cfg(
            config,
            manager_modules=DEFAULT_MANAGER_MODULES,
            source_path=config_path,
        )

        assert cfg.enable_sensor is False
        assert cfg.robot.enable_sensor is False
        assert [sensor.uid for sensor in [*cfg.sensor, *cfg.robot.sensors]] == [
            "cam_high",
            "cam_right_wrist",
            "cam_left_wrist",
        ]

    @pytest.mark.parametrize("field_name", ("robot", "sensor"))
    def test_configured_task_program_rejects_top_level_embodiment_fields(
        self,
        tmp_path,
        field_name: str,
    ) -> None:
        """A deployment obtains both robot and sensors from its embodiment."""
        self._write_deployment(tmp_path)
        config = self._minimal_gym_config()
        config[field_name] = {} if field_name == "robot" else []

        with pytest.raises(ValueError, match="embodiment.component"):
            config_to_cfg(
                config,
                manager_modules=DEFAULT_MANAGER_MODULES,
                source_path=tmp_path / "task.ur5.yaml",
            )

    def test_embodiment_requires_an_explicit_sensor_suite(self, tmp_path) -> None:
        """Even an empty sensor suite is an explicit embodiment-owned field."""
        self._write_deployment(tmp_path)
        embodiment_path = tmp_path / "embodiment.yaml"
        embodiment = load_config(embodiment_path)
        embodiment.pop("sensor")
        save_config(embodiment_path, embodiment)
        config = self._minimal_gym_config()

        with pytest.raises(ValueError, match="missing required fields.*sensor"):
            config_to_cfg(
                config,
                manager_modules=DEFAULT_MANAGER_MODULES,
                source_path=tmp_path / "env.yaml",
            )

    def test_task_program_requires_embodiment_skill_profile(self, tmp_path) -> None:
        """A Task Program embodiment must expose semantic capabilities."""
        self._write_deployment(tmp_path)
        component_path = tmp_path / "embodiment.yaml"
        component = load_config(component_path)
        component.pop("skill_profile")
        save_config(component_path, component)

        with pytest.raises(
            ValueError,
            match="embodiment component must declare skill_profile",
        ):
            config_to_cfg(
                self._minimal_gym_config(),
                manager_modules=DEFAULT_MANAGER_MODULES,
                source_path=tmp_path / "env.yaml",
            )

    def test_task_integration_requires_scene_binding(self, tmp_path) -> None:
        """Every task integration owns one semantic scene binding."""
        self._write_deployment(tmp_path)
        integration_path = tmp_path / "integration.yaml"
        integration = load_config(integration_path)
        integration.pop("scene_binding")
        save_config(integration_path, integration)

        with pytest.raises(
            ValueError,
            match="task integration is missing required fields.*scene_binding",
        ):
            config_to_cfg(
                self._minimal_gym_config(),
                manager_modules=DEFAULT_MANAGER_MODULES,
                source_path=tmp_path / "env.yaml",
            )

    def test_task_program_rejects_separate_scene_binding_component(
        self,
        tmp_path,
    ) -> None:
        """The removed three-path format fails instead of being ignored."""
        self._write_deployment(tmp_path)
        config = self._minimal_gym_config()
        task_program = config["task_program"]
        assert type(task_program) is dict
        task_program["scene_binding"] = "scene_binding.yaml"

        with pytest.raises(ValueError, match="unsupported fields.*scene_binding"):
            config_to_cfg(
                config,
                manager_modules=DEFAULT_MANAGER_MODULES,
                source_path=tmp_path / "env.yaml",
            )

    def test_environment_component_rejects_task_program_metadata(
        self,
        tmp_path,
    ) -> None:
        """Reusable environments cannot own Task Program selections."""
        self._write_deployment(tmp_path)
        environment_path = tmp_path / "env.yaml"
        environment = load_config(environment_path)
        integration = load_config(tmp_path / "integration.yaml")
        environment["task_program"] = integration["scene_binding"]
        save_config(environment_path, environment)

        with pytest.raises(ValueError, match="unsupported fields.*task_program"):
            config_to_cfg(
                self._minimal_gym_config(),
                manager_modules=DEFAULT_MANAGER_MODULES,
                source_path=tmp_path / "task.ur5.yaml",
            )

    def test_embodiment_rejects_removed_task_program_metadata_name(
        self,
        tmp_path,
    ) -> None:
        """The former ambiguous embodiment metadata key is not accepted."""
        self._write_deployment(tmp_path)
        component_path = tmp_path / "embodiment.yaml"
        component = load_config(component_path)
        component["task_program"] = component.pop("skill_profile")
        save_config(component_path, component)

        with pytest.raises(ValueError, match="unsupported fields.*task_program"):
            config_to_cfg(
                self._minimal_gym_config(),
                manager_modules=DEFAULT_MANAGER_MODULES,
                source_path=tmp_path / "env.yaml",
            )

    def test_environment_rejects_embodiment_owned_sensors(self, tmp_path) -> None:
        """Environments cannot silently add or replace embodiment sensors."""
        self._write_deployment(tmp_path)
        environment_path = tmp_path / "env.yaml"
        environment = load_config(environment_path)
        environment["simulation"]["sensor"] = []
        save_config(environment_path, environment)
        config = self._minimal_gym_config()

        with pytest.raises(ValueError, match="unsupported fields.*sensor"):
            config_to_cfg(
                config,
                manager_modules=DEFAULT_MANAGER_MODULES,
                source_path=tmp_path / "task.ur5.yaml",
            )

    def test_components_are_resolved_from_gym_config_source(
        self,
        tmp_path,
    ) -> None:
        """All component paths are relative to their Gym config file."""
        gym_dir = tmp_path / "gym" / "task"
        gym_dir.mkdir(parents=True)
        self._write_deployment(tmp_path / "deployment")
        gym_path = gym_dir / "gym_config.json"
        config = self._minimal_gym_config()
        task_program = config["task_program"]
        assert type(task_program) is dict
        for field_name in (
            "program",
            "integration",
            "execution_policy",
        ):
            task_program[field_name] = f"../../deployment/{task_program[field_name]}"
        config["environment"] = {"component": "../../deployment/env.yaml"}
        config["embodiment"] = {"component": "../../deployment/embodiment.yaml"}

        cfg = config_to_cfg(
            config,
            manager_modules=DEFAULT_MANAGER_MODULES,
            source_path=gym_path,
        )

        assert cfg.task_program.program_id == "configured_pick"
        assert cfg.task_program.integration.scene_registry == CUBE_SCENE_REGISTRY_ID
        assert get_env_spec(str(config["id"])).task_program_registration is not None

    def test_build_env_cfg_loads_source_relative_task_program(
        self,
        tmp_path,
    ) -> None:
        """The normal file launcher attaches the decoded program before init."""
        gym_dir = tmp_path / "gym"
        gym_dir.mkdir()
        self._write_deployment(tmp_path / "deployment")
        gym_path = gym_dir / "gym_config.json"
        config = self._minimal_gym_config()
        task_program = config["task_program"]
        assert type(task_program) is dict
        for field_name in (
            "program",
            "integration",
            "execution_policy",
        ):
            task_program[field_name] = f"../deployment/{task_program[field_name]}"
        config["environment"] = {"component": "../deployment/env.yaml"}
        config["embodiment"] = {"component": "../deployment/embodiment.yaml"}
        save_config(gym_path, config)
        args = argparse.Namespace(
            gym_config=str(gym_path),
            num_envs=1,
            device="cpu",
            headless=True,
            renderer=None,
            gpu_id=0,
            arena_space=2.0,
            max_episodes=None,
            filter_visual_rand=False,
            filter_dataset_saving=False,
            preview=False,
            action_config=None,
        )

        cfg, _, _ = build_env_cfg_from_args(args)

        assert cfg.task_program.program_id == "configured_pick"

    def test_cli_program_override_is_selected_and_loaded_once(
        self,
        tmp_path,
        monkeypatch,
    ) -> None:
        """The CLI override replaces the Gym path at the single loader boundary."""
        from embodichain.lab.task_program.language import loader

        gym_path = tmp_path / "gym_config.json"
        override_path = tmp_path / "override.yaml"
        save_config(override_path, self._task_program_payload())
        deployment_dir = self._write_deployment(
            tmp_path / "deployment",
            include_program=False,
        )
        (deployment_dir / "program.yaml").write_text(
            "this configured program must not be loaded\n",
            encoding="utf-8",
        )
        config = self._minimal_gym_config()
        task_program = config["task_program"]
        assert type(task_program) is dict
        for field_name in (
            "program",
            "integration",
            "execution_policy",
        ):
            task_program[field_name] = str(deployment_dir / task_program[field_name])
        config["environment"] = {"component": str(deployment_dir / "env.yaml")}
        config["embodiment"] = {"component": str(deployment_dir / "embodiment.yaml")}
        save_config(gym_path, config)
        args = argparse.Namespace(
            gym_config=str(gym_path),
            task_program=str(override_path),
            num_envs=1,
            device="cpu",
            headless=True,
            renderer=None,
            gpu_id=0,
            arena_space=2.0,
            max_episodes=None,
            filter_visual_rand=False,
            filter_dataset_saving=False,
            preview=False,
            action_config=None,
        )
        calls: list[str] = []
        original = loader.load_task_program

        def load_once(path, **kwargs):
            calls.append(str(path))
            return original(path, **kwargs)

        monkeypatch.setattr(loader, "load_task_program", load_once)

        cfg, _, _ = build_env_cfg_from_args(args)

        assert cfg.task_program.program_id == "configured_pick"
        assert calls == [str(override_path)]

    def test_registration_drift_fails_during_repeated_config_load(
        self,
        tmp_path,
        monkeypatch,
    ) -> None:
        """A repeated config load rejects drift in its registered integration."""
        from embodichain.lab.task_program.language import loader

        deployment_dir = self._write_deployment(tmp_path / "deployment")
        program_path = deployment_dir / "program.yaml"
        config = self._minimal_gym_config()
        task_program = config["task_program"]
        assert type(task_program) is dict
        for field_name in (
            "program",
            "integration",
            "execution_policy",
        ):
            task_program[field_name] = str(deployment_dir / task_program[field_name])
        config["environment"] = {"component": str(deployment_dir / "env.yaml")}
        config["embodiment"] = {"component": str(deployment_dir / "embodiment.yaml")}
        config_to_cfg(config, manager_modules=DEFAULT_MANAGER_MODULES)
        registration = get_env_spec(str(config["id"])).task_program_registration
        assert registration is not None
        binding = registration.scene_binding.rigid_objects[0]
        original_semantic_type = binding.semantic_type
        object.__setattr__(binding, "semantic_type", "changed_cube")
        loader_calls: list[str] = []
        original_load = loader.load_task_program

        def tracked_load(path, **kwargs):
            loader_calls.append(str(path))
            return original_load(path, **kwargs)

        monkeypatch.setattr(loader, "load_task_program", tracked_load)

        try:
            with pytest.raises(IntegrationFingerprintMismatch, match="changed"):
                config_to_cfg(config, manager_modules=DEFAULT_MANAGER_MODULES)
        finally:
            object.__setattr__(binding, "semantic_type", original_semantic_type)

        assert loader_calls == [str(program_path)]

    def test_config_to_cfg_uses_cwd_without_source_path(
        self,
        tmp_path,
        monkeypatch,
    ) -> None:
        """Dictionary-only callers retain explicit current-directory semantics."""
        self._write_deployment(tmp_path)
        monkeypatch.chdir(tmp_path)
        config = self._minimal_gym_config()

        cfg = config_to_cfg(config, manager_modules=DEFAULT_MANAGER_MODULES)

        assert cfg.task_program.program_id == "configured_pick"

    @pytest.mark.parametrize("value", [None, True, 1, {}, "", " program.yaml"])
    def test_component_path_rejects_ambiguous_values(
        self,
        tmp_path,
        value,
    ) -> None:
        """A component path rejects coercion, null, and outer whitespace."""
        self._write_deployment(tmp_path)
        config = self._minimal_gym_config()
        task_program = config["task_program"]
        assert type(task_program) is dict
        task_program["program"] = value

        with pytest.raises((TypeError, ValueError), match="task_program.program"):
            config_to_cfg(
                config,
                manager_modules=DEFAULT_MANAGER_MODULES,
                source_path=tmp_path / "env.yaml",
            )

    @pytest.mark.parametrize(
        "removed_field",
        [
            "task_program_dir",
            "task_program_path",
            "task_program_integration_path",
        ],
    )
    def test_removed_task_program_path_fields_fail_closed(
        self,
        removed_field: str,
    ) -> None:
        """Removed bundle and two-path formats fail instead of being ignored."""
        config = self._minimal_gym_config()
        config[removed_field] = "removed.yaml"

        with pytest.raises(ValueError, match="component mapping"):
            config_to_cfg(config, manager_modules=DEFAULT_MANAGER_MODULES)

    @pytest.mark.parametrize(
        ("field_name", "filename"),
        (
            ("program", "program.yaml"),
            ("integration", "integration.yaml"),
            ("execution_policy", "policy.yaml"),
        ),
    )
    def test_missing_component_fails_before_environment_init(
        self,
        tmp_path,
        field_name: str,
        filename: str,
    ) -> None:
        """Every selected component must be an existing regular file."""
        deployment = self._write_deployment(tmp_path)
        (deployment / filename).unlink()
        config = self._minimal_gym_config()

        with pytest.raises(FileNotFoundError, match=f"task_program.{field_name}"):
            config_to_cfg(
                config,
                manager_modules=DEFAULT_MANAGER_MODULES,
                source_path=tmp_path / "env.yaml",
            )

    def test_integration_component_requires_yaml_extension(
        self,
        tmp_path,
    ) -> None:
        """Task integrations use one explicit YAML component format."""
        self._write_deployment(tmp_path)
        save_config(
            tmp_path / "integration.json",
            load_config(_CUBE_INTEGRATION_PATH),
        )
        config = self._minimal_gym_config()
        task_program = config["task_program"]
        assert type(task_program) is dict
        task_program["integration"] = "integration.json"

        with pytest.raises(ValueError, match="task_program.integration"):
            config_to_cfg(
                config,
                manager_modules=DEFAULT_MANAGER_MODULES,
                source_path=tmp_path / "env.yaml",
            )

    def test_task_integration_rejects_removed_version_field(
        self,
        tmp_path,
    ) -> None:
        """Component declarations contain no compatibility version field."""
        self._write_deployment(tmp_path)
        integration = load_config(tmp_path / "integration.yaml")
        integration["version"] = 1
        save_config(tmp_path / "integration.yaml", integration)
        config = self._minimal_gym_config()

        with pytest.raises(ValueError, match="unsupported fields.*version"):
            config_to_cfg(
                config,
                manager_modules=DEFAULT_MANAGER_MODULES,
                source_path=tmp_path / "env.yaml",
            )

    @pytest.mark.parametrize("extension", ["json", "yaml"])
    @pytest.mark.parametrize(
        ("field_name", "invalid_value"),
        [
            ("tiled_enabled", "false"),
            ("upsample_ratio", "2.0"),
            ("exposure_compensation", "1.0"),
        ],
    )
    def test_gym_config_rejects_wrongly_typed_dlss_scalars(
        self,
        tmp_path: Path,
        extension: str,
        field_name: str,
        invalid_value: object,
    ) -> None:
        """Malformed file values fail at DLSS decoding with the offending field name."""
        config = {
            "id": "EmbodiedEnv-v1",
            "physics": "default",
            "env": {},
            "robot": {
                "class_type": "URRobot",
                "robot_type": "ur5",
                "uid": "TestUR5",
            },
            "render_cfg": {"dlss": {field_name: invalid_value}},
        }
        config_path = tmp_path / f"gym_config.{extension}"
        save_config(config_path, config)

        with pytest.raises(ValueError, match=field_name):
            config_to_cfg(
                load_config(config_path), manager_modules=DEFAULT_MANAGER_MODULES
            )

    @pytest.mark.parametrize("suffix", ["yaml", "json"])
    @pytest.mark.parametrize("enabled", [None, False, True])
    def test_gym_config_preserves_entity_gizmo_startup_preference(
        self, tmp_path: Path, suffix: str, enabled: bool | None
    ) -> None:
        """Task deployments default to native interaction and can opt out."""
        config = {
            "id": "EmbodiedEnv-v1",
            "physics": "default",
            "env": {},
            "robot": {"uid": "TestRobot"},
        }
        if enabled is not None:
            config["enable_entity_gizmo"] = enabled
        config_path = tmp_path / f"gym_config.{suffix}"
        save_config(config_path, config)

        cfg = config_to_cfg(
            load_config(config_path), manager_modules=DEFAULT_MANAGER_MODULES
        )

        assert cfg.sim_cfg.enable_entity_gizmo is (enabled is not False)

    @pytest.mark.parametrize("suffix", ["yaml", "json"])
    @pytest.mark.parametrize(
        "settings", [None, {}, {"ik_solver": "embodichain"}, {"ik_start_enabled": True}]
    )
    def test_gym_config_parses_automatic_robot_gizmo_settings(
        self, tmp_path: Path, suffix: str, settings: dict | None
    ) -> None:
        """Deployments may disable automatic IK controls or select their solver."""
        path = tmp_path / f"gym_config.{suffix}"
        save_config(
            path,
            {
                "id": "EmbodiedEnv-v1",
                "physics": "default",
                "env": {},
                "robot": {"uid": "robot"},
                "robot_ik_gizmo": settings,
            },
        )
        cfg = config_to_cfg(load_config(path), manager_modules=DEFAULT_MANAGER_MODULES)
        if settings is None:
            assert cfg.sim_cfg.robot_ik_gizmo is None
        else:
            assert cfg.sim_cfg.robot_ik_gizmo.ik_solver == settings.get(
                "ik_solver", "dexsim"
            )
            assert cfg.sim_cfg.robot_ik_gizmo.ik_start_enabled is settings.get(
                "ik_start_enabled", False
            )

    def test_yaml_gym_config_parses_to_cfg(self, tmp_path):
        config = {
            "id": "EmbodiedEnv-v1",
            "physics": "default",
            "seed": 2026,
            "max_episode_steps": 100,
            "physics_config": {
                "gravity": [0.0, 0.0, -1.62],
                "bounce_threshold": 1.5,
                "enable_ccd": True,
                "length_tolerance": 0.02,
                "speed_tolerance": 0.1,
            },
            "render_cfg": {
                "renderer": "rt",
                "spp": 4,
                "tone_mapping_enabled": True,
                "tone_mapping_type": "aces",
                "tone_mapping_exposure": 1.25,
                "denoising": {
                    "window": "optix",
                    "offscreen": "nrd",
                },
                "dlss": {
                    "dlss_quality": 1,
                    "tiled_enabled": False,
                    "tiled_gutter_pixels": 0,
                    "tiled_overscan_pixels": 0,
                    "frame_time_delta_ms": 1000 / 240,
                },
                "nrd": {
                    "max_accumulated_frame_num": 24,
                    "taa_min_current_weight": 0.125,
                },
            },
            "visualization": {
                "backend": "viser",
                "scene_fps": 12.5,
                "viser_server": {
                    "host": "0.0.0.0",
                    "port": 9000,
                },
            },
            "env": {
                "sim_steps_per_control": 2,
                "target_control_frequency": 20.0,
                "events": {
                    "global_light": {
                        "func": "randomize_emission_light",
                        "mode": "interval",
                        "interval_step": 7,
                        "is_global": True,
                        "params": {"intensity_range": [0.1, 0.9]},
                    }
                },
                "observations": {},
                "rewards": {},
            },
            "robot": {
                "uid": "TestRobot",
                "urdf_cfg": {
                    "components": [
                        {
                            "component_type": "arm",
                            "urdf_path": "UniversalRobots/UR5/UR5.urdf",
                        }
                    ]
                },
                "init_pos": [0.0, 0.0, 0.0],
                "init_rot": [0.0, 0.0, 0.0],
                "init_qpos": [0.0] * 6,
            },
        }

        config_path = tmp_path / "gym_config.yaml"
        save_config(config_path, config)

        loaded = load_config(config_path)
        cfg = config_to_cfg(loaded, manager_modules=DEFAULT_MANAGER_MODULES)

        assert cfg.max_episode_steps == 100
        assert cfg.seed == 2026
        assert cfg.events.global_light.interval_step == 7
        assert cfg.events.global_light.is_global is True
        assert cfg.robot.uid == "TestRobot"
        assert cfg.sim_steps_per_control == 2
        assert cfg.target_control_frequency == 20.0
        np.testing.assert_array_equal(
            cfg.sim_cfg.physics_config.gravity, [0.0, 0.0, -1.62]
        )
        assert cfg.sim_cfg.physics_config.bounce_threshold == 1.5
        assert cfg.sim_cfg.physics_config.enable_ccd is True
        assert cfg.sim_cfg.physics_config.length_tolerance == 0.02
        assert cfg.sim_cfg.physics_config.speed_tolerance == 0.1
        assert cfg.sim_cfg.render_cfg.renderer == "rt"
        assert cfg.sim_cfg.render_cfg.spp == 4
        assert cfg.sim_cfg.render_cfg.tone_mapping_enabled is True
        assert cfg.sim_cfg.render_cfg.tone_mapping_type == "aces"
        assert cfg.sim_cfg.render_cfg.tone_mapping_exposure == 1.25
        from embodichain.lab.sim import DenoisingCfg, DLSSCfg, NRDCfg
        import dexsim

        assert isinstance(cfg.sim_cfg.render_cfg.denoising, DenoisingCfg)
        assert isinstance(cfg.sim_cfg.render_cfg.dlss, DLSSCfg)
        assert isinstance(cfg.sim_cfg.render_cfg.nrd, NRDCfg)
        world_config = dexsim.WorldConfig()
        cfg.sim_cfg.render_cfg.apply_to_dexsim_config(world_config)
        assert (
            world_config.rt_pipeline_config.window.mode
            == dexsim.types.RTRenderMode.OPTIX_DENOISE
        )
        assert (
            world_config.rt_pipeline_config.offscreen.mode
            == dexsim.types.RTRenderMode.NRD_RELAX
        )
        assert world_config.dlss_config.dlss_quality == 1
        assert world_config.dlss_config.tiled_enabled is False
        assert world_config.dlss_config.tiled_gutter_pixels == 0
        assert getattr(world_config.dlss_config, "tiled_overscan_pixels", 0) == 0
        assert world_config.dlss_config.frame_time_delta_ms == pytest.approx(1000 / 240)
        assert (
            world_config.postprocess_config.tone_mapping_type
            == dexsim.types.ToneMappingType.ACES
        )
        assert world_config.nrd_config.max_accumulated_frame_num == 24
        assert world_config.nrd_config.taa_min_current_weight == pytest.approx(0.125)
        assert cfg.sim_cfg.visualization.backend == "viser"
        assert cfg.sim_cfg.visualization.scene_fps == 12.5
        assert cfg.sim_cfg.visualization.viser_server.host == "0.0.0.0"
        assert cfg.sim_cfg.visualization.viser_server.port == 9000

    def test_json_dataset_save_failed_episodes_parses_from_top_level(self, tmp_path):
        config = {
            "id": "EmbodiedEnv-v1",
            "physics": "default",
            "env": {
                "events": {},
                "observations": {},
                "rewards": {},
                "dataset": {
                    "lerobot": {
                        "func": "LeRobotRecorder",
                        "mode": "save",
                        "save_failed_episodes": True,
                        "params": {},
                    }
                },
            },
            "robot": {
                "uid": "TestRobot",
                "urdf_cfg": {
                    "components": [
                        {
                            "component_type": "arm",
                            "urdf_path": "UniversalRobots/UR5/UR5.urdf",
                        }
                    ]
                },
                "init_pos": [0.0, 0.0, 0.0],
                "init_rot": [0.0, 0.0, 0.0],
                "init_qpos": [0.0] * 6,
            },
        }

        config_path = tmp_path / "gym_config.json"
        save_config(config_path, config)

        loaded = load_config(config_path)
        cfg = config_to_cfg(loaded, manager_modules=DEFAULT_MANAGER_MODULES)

        assert cfg.dataset.lerobot.save_failed_episodes is True
        assert "save_failed_episodes" not in cfg.dataset.lerobot.params

    def test_build_env_cfg_applies_modifier_before_parsing(self, tmp_path):
        config = {
            "id": "EmbodiedEnv-v1",
            "physics": "default",
            "max_episode_steps": 100,
            "physics_config": {
                "gravity": [0.0, 0.0, -3.71],
                "enable_ccd": True,
            },
            "render_cfg": {
                "renderer": "rt",
                "spp": 8,
                "tone_mapping_enabled": True,
            },
            "env": {"events": {}, "observations": {}, "rewards": {}},
            "robot": {
                "uid": "TestRobot",
                "urdf_cfg": {
                    "components": [
                        {
                            "component_type": "arm",
                            "urdf_path": "UniversalRobots/UR5/UR5.urdf",
                        }
                    ]
                },
                "init_pos": [0.0, 0.0, 0.0],
                "init_rot": [0.0, 0.0, 0.0],
                "init_qpos": [0.0] * 6,
            },
        }
        config_path = tmp_path / "gym_config.yaml"
        save_config(config_path, config)
        args = argparse.Namespace(
            gym_config=str(config_path),
            num_envs=1,
            device="cpu",
            headless=True,
            renderer="fast-rt",
            gpu_id=0,
            arena_space=2.0,
            max_episodes=None,
            filter_visual_rand=False,
            filter_dataset_saving=False,
            preview=False,
            action_config=None,
        )

        cfg, merged_config, _ = build_env_cfg_from_args(
            args,
            gym_config_modifier=lambda value: value.update(max_episode_steps=321),
        )

        assert merged_config["max_episode_steps"] == 321
        assert cfg.max_episode_steps == 321
        np.testing.assert_array_equal(
            cfg.sim_cfg.physics_config.gravity, [0.0, 0.0, -3.71]
        )
        assert cfg.sim_cfg.physics_config.enable_ccd is True
        assert cfg.sim_cfg.render_cfg.renderer == "fast-rt"
        assert cfg.sim_cfg.render_cfg.spp == 8
        assert cfg.sim_cfg.render_cfg.tone_mapping_enabled is True

    @pytest.mark.parametrize(
        ("replay_mode", "expected"),
        [("control", True), ("dynamic", False)],
    )
    def test_control_replay_disables_dataset_saving(
        self, tmp_path, replay_mode, expected
    ):
        config = {
            "id": "EmbodiedEnv-v1",
            "physics": "default",
            "max_episode_steps": 100,
            "env": {
                "events": {},
                "observations": {},
                "rewards": {},
                "dataset": {
                    "lerobot": {
                        "func": "LeRobotRecorder",
                        "mode": "save",
                        "params": {},
                    }
                },
            },
            "robot": {
                "uid": "TestRobot",
                "urdf_cfg": {
                    "components": [
                        {
                            "component_type": "arm",
                            "urdf_path": "UniversalRobots/UR5/UR5.urdf",
                        }
                    ]
                },
                "init_pos": [0.0, 0.0, 0.0],
                "init_rot": [0.0, 0.0, 0.0],
                "init_qpos": [0.0] * 6,
            },
        }
        config_path = tmp_path / "gym_config.json"
        save_config(config_path, config)
        args = argparse.Namespace(
            gym_config=str(config_path),
            num_envs=1,
            device="cpu",
            headless=True,
            renderer="rasterization",
            gpu_id=0,
            arena_space=2.0,
            max_episodes=None,
            filter_visual_rand=False,
            filter_dataset_saving=False,
            preview=False,
            replay=True,
            replay_mode=replay_mode,
            action_config=None,
        )

        cfg, _, _ = build_env_cfg_from_args(args)

        assert cfg.filter_dataset_saving is expected


class _StubRobot:
    def __init__(self, dof: int):
        self.dof = dof
        self.uid = "robot"


class _StubArticulation:
    def __init__(self, dof: int, uid: str):
        self.dof = dof
        self.uid = uid


class _StubRigidObject:
    def __init__(self, uid: str):
        self.uid = uid


def _stub_env(robot_dof=6, articulations=None, rigid_objects=None):
    return SimpleNamespace(
        robot=_StubRobot(robot_dof),
        sim=SimpleNamespace(
            _articulations={
                uid: _StubArticulation(d, uid)
                for uid, d in (articulations or {}).items()
            },
            _rigid_objects={
                uid: _StubRigidObject(uid) for uid in (rigid_objects or [])
            },
        ),
    )


def test_build_trajectory_buffer_shapes():
    env = _stub_env(robot_dof=6, articulations={"drawer": 2}, rigid_objects=["cube"])
    num_envs = 3
    action_space = gymnasium.spaces.Box(
        low=-1, high=1, shape=(num_envs, 6), dtype=np.float32
    )
    buf = build_trajectory_buffer(
        env, max_steps=10, num_envs=num_envs, device="cpu", action_space=action_space
    )
    assert tuple(buf.batch_size) == (num_envs, 10)
    assert tuple(buf["states"]["robot"]["root_pose"].shape) == (num_envs, 10, 7)
    assert tuple(buf["states"]["robot"]["qpos"].shape) == (num_envs, 10, 6)
    assert tuple(buf["states"]["robot"]["qvel"].shape) == (num_envs, 10, 6)
    assert tuple(buf["states"]["articulations"]["drawer"]["qpos"].shape) == (
        num_envs,
        10,
        2,
    )
    assert tuple(buf["states"]["rigid_objects"]["cube"]["pose"].shape) == (
        num_envs,
        10,
        7,
    )
    assert tuple(buf["states"]["rigid_objects"]["cube"]["lin_vel"].shape) == (
        num_envs,
        10,
        3,
    )
    assert tuple(buf["actions"].shape) == (num_envs, 10, 6)


def test_build_trajectory_buffer_uids_filter():
    env = _stub_env(
        robot_dof=6,
        articulations={"drawer": 2, "door": 1},
        rigid_objects=["cube", "ball"],
    )
    buf = build_trajectory_buffer(
        env, max_steps=5, num_envs=1, device="cpu", uids=["cube"]
    )
    assert "articulations" not in buf["states"].keys()  # drawer/door filtered out
    assert "rigid_objects" in buf["states"].keys()
    assert "cube" in buf["states"]["rigid_objects"].keys()
    assert "ball" not in buf["states"]["rigid_objects"].keys()


@pytest.mark.parametrize("uids", [None, ["wire"], ["other"]])
def test_cable_trajectory_buffer_preserves_topology_and_uid_selection(uids):
    env = _stub_env()
    env.sim._cable_objects = {
        "wire": SimpleNamespace(data=SimpleNamespace(num_segments=3)),
        "other": SimpleNamespace(data=SimpleNamespace(num_segments=5)),
    }
    buffer = build_trajectory_buffer(
        env, max_steps=4, num_envs=2, device="cpu", uids=uids
    )
    cables = buffer["states", "cables"]
    assert set(cables.keys()) == set(uids or env.sim._cable_objects)
    for uid in cables.keys():
        state = cables[uid, "segment_state_w"]
        assert state.shape == (2, 4, env.sim._cable_objects[uid].data.num_segments, 13)
        assert state.dtype == torch.float32


def test_load_trajectory_validates_and_returns_dict(tmp_path):
    data = {
        "states": TensorDict({"a": torch.zeros(1, 4)}, batch_size=[1, 4]),
        "actions": torch.zeros(1, 4, 3),
        "meta": {"num_steps": 4, "num_envs": 1, "lengths": [4]},
    }
    p = tmp_path / "traj.pt"
    torch.save(data, p)
    loaded = load_trajectory(str(p))
    assert loaded["meta"]["num_steps"] == 4

    with pytest.raises(ValueError):
        load_trajectory({"states": torch.zeros(1)})


def test_load_trajectory_rejects_misaligned_state_action_steps():
    num_envs = 1
    num_steps = 2
    states = TensorDict(
        {"robot": {"qpos": torch.zeros(num_envs, num_steps, 3)}},
        batch_size=[num_envs, num_steps],
    )
    data = {
        "states": states,
        "actions": torch.zeros(num_envs, num_steps + 1, 3),
        "meta": {
            "num_steps": num_steps,
            "num_envs": num_envs,
            "lengths": [num_steps],
        },
    }

    with pytest.raises(ValueError, match="actions shape"):
        load_trajectory(data)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_launcher_omissions_preserve_runtime_configuration() -> None:
    parser = argparse.ArgumentParser()
    add_env_launcher_args_to_parser(parser, require_gym_config=True)
    args = parser.parse_args(["--gym_config", "task.yaml"])
    config = dict(
        physics="newton",
        num_envs=8,
        arena_space=2.5,
        gpu_id=1,
        device="cuda:1",
        headless=True,
        seed=123,
    )
    assert merge_args_with_gym_config(args, config) == config


def test_configured_real2sim_profile_resolves_from_task_before_dataset_override(
    tmp_path, monkeypatch
) -> None:
    """The launch selector survives parsing without becoming an EnvCfg field."""
    path = tmp_path / "deployment/task.yaml"
    path.parent.mkdir()
    save_config(
        path,
        {
            "id": "ConfiguredSource-v0",
            "physics": "default",
            "real2sim": {"profile": "profiles/collection.yaml"},
            "env": {"dataset": {}},
        },
    )
    parser = argparse.ArgumentParser()
    add_env_launcher_args_to_parser(parser, require_gym_config=True)
    args = parser.parse_args(["--gym-config", str(path)])
    args.expansion_dataset_dir = str(tmp_path / "data")
    observed = {}

    def parse(config, **kwargs):
        observed.update(config)
        return SimpleNamespace()

    monkeypatch.setattr("embodichain.lab.gym.utils.gym_utils.config_to_cfg", parse)
    monkeypatch.chdir(tmp_path)
    _, resolved, _ = build_env_cfg_from_args(args)
    assert resolved["real2sim"]["profile"] == str(
        path.parent / "profiles/collection.yaml"
    )
    assert resolved["env"]["dataset"] == {}
    assert "real2sim" not in observed


@pytest.mark.parametrize(
    "binding",
    [None, {}, {"profile": ""}, {"profile": "a.yaml", "provider": "arbitrary"}],
)
def test_configured_real2sim_rejects_invalid_launch_selection(
    tmp_path, binding
) -> None:
    path = tmp_path / "task.yaml"
    save_config(
        path, {"id": "InvalidSource-v0", "physics": "default", "real2sim": binding}
    )
    parser = argparse.ArgumentParser()
    add_env_launcher_args_to_parser(parser, require_gym_config=True)
    with pytest.raises(ValueError, match="real2sim"):
        build_env_cfg_from_args(parser.parse_args(["--gym-config", str(path)]))


def test_launcher_explicit_runtime_overrides_win() -> None:
    parser = argparse.ArgumentParser()
    add_env_launcher_args_to_parser(parser, require_gym_config=True)
    args = parser.parse_args(
        [
            "--gym_config",
            "task.yaml",
            "--num_envs",
            "2",
            "--arena_space",
            "3",
            "--gpu_id",
            "0",
            "--seed",
            "0",
        ]
    )
    config = dict(physics="newton", num_envs=8, arena_space=2.5, gpu_id=1, seed=123)
    merged = merge_args_with_gym_config(args, config)
    assert (
        merged["num_envs"],
        merged["arena_space"],
        merged["gpu_id"],
        merged["seed"],
    ) == (2, 3.0, 0, 0)


def test_launcher_can_explicitly_disable_configured_headless() -> None:
    parser = argparse.ArgumentParser()
    add_env_launcher_args_to_parser(parser, require_gym_config=True)
    args = parser.parse_args(["--gym_config", "task.yaml", "--no-headless"])
    merged = merge_args_with_gym_config(args, {"physics": "default", "headless": True})
    assert merged["headless"] is False


@pytest.mark.parametrize("suffix", ["yaml", "json"])
def test_gym_config_loads_gaussian_preset_and_single_visual(tmp_path, suffix):
    from embodichain.lab.sim.cfg import GaussianSplatCfg

    resource = tmp_path / "scan.ply"
    resource.write_text("fixture")
    config = {
        "id": "EmbodiedEnv-v1",
        "physics": "default",
        "env": {},
        "robot": {"uid": "robot"},
        "render_cfg": {"preset": "gaussian", "spp": 4},
        "visual_object": [
            {
                "uid": "room",
                "visuals": {"type": "gaussian_splat", "file_path": str(resource)},
            }
        ],
    }
    path = tmp_path / f"gaussian.{suffix}"
    save_config(path, config)
    cfg = config_to_cfg(load_config(path), manager_modules=DEFAULT_MANAGER_MODULES)
    assert cfg.sim_cfg.render_cfg.renderer == "hybrid"
    assert cfg.sim_cfg.render_cfg.gaussian.enabled is True
    assert cfg.sim_cfg.render_cfg.denoising.offscreen == "optix"
    assert cfg.sim_cfg.render_cfg.spp == 4
    element = cfg.visual_object[0].visuals[0]
    assert element.id == "appearance"
    assert isinstance(element.representation, GaussianSplatCfg)
    assert element.representation.file_path == str(resource)
    config["renderer"] = "fast-rt"
    overridden = config_to_cfg(config, manager_modules=DEFAULT_MANAGER_MODULES)
    assert overridden.sim_cfg.render_cfg.renderer == "fast-rt"
    assert cfg.sim_cfg.render_cfg.renderer == "hybrid"


@pytest.mark.parametrize(
    "collection", ["background", "rigid_object", "rigid_object_group"]
)
def test_mesh_asset_paths_resolve_collision_and_visual_geometry(
    collection: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Separate render meshes use the same asset resolver as collision meshes."""
    paths = {
        "TaskMeshes/collision.obj": str(tmp_path / "collision.obj"),
        "TaskMeshes/visual.glb": str(tmp_path / "visual.glb"),
    }
    monkeypatch.setattr("embodichain.data.get_data_path", paths.__getitem__)
    obj = {
        "uid": "cup",
        "shape": {"shape_type": "Mesh", "fpath": "TaskMeshes/collision.obj"},
        "visual_shape": {"shape_type": "Mesh", "fpath": "TaskMeshes/visual.glb"},
    }
    entries = [obj]
    if collection == "rigid_object_group":
        entries = [{"uid": "cups", "rigid_objects": {"cup": obj}}]
    cfg = config_to_cfg(
        {
            "id": "EmbodiedEnv-v1",
            "physics": "default",
            "env": {},
            "robot": {"uid": "robot"},
            collection: entries,
        },
        manager_modules=DEFAULT_MANAGER_MODULES,
    )
    parsed = getattr(cfg, collection)[0]
    if collection == "rigid_object_group":
        parsed = parsed.rigid_objects["cup"]
    assert parsed.shape.fpath == paths["TaskMeshes/collision.obj"]
    assert parsed.visual_shape is None
    assert parsed.visuals[0].representation.fpath == paths["TaskMeshes/visual.glb"]


@pytest.mark.parametrize(
    "collection", ["background", "rigid_object", "rigid_object_group"]
)
@pytest.mark.parametrize("variant", [False, True])
def test_nested_physical_mesh_paths_resolve_from_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, collection: str, variant: bool
) -> None:
    from embodichain.data import constants

    root = tmp_path / "data"
    path = root / "meshes" / "piece.obj"
    path.parent.mkdir(parents=True)
    path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.chdir(outside)
    monkeypatch.setattr(constants, "EMBODICHAIN_DEFAULT_DATA_ROOT", str(root))
    compound = {
        "shape_type": "Compound",
        "parts": [
            {
                "shape": {
                    "shape_type": "Mesh",
                    "fpath": "meshes/piece.obj",
                    "collision": {"approximation": "convex_hull"},
                }
            }
        ],
    }
    body_type = "static" if collection == "background" else "dynamic"
    obj = {"uid": "piece", "body_type": body_type, "shape": compound}
    if variant:
        obj = {
            "uid": "piece",
            "body_type": body_type,
            "shape": {"shape_type": "Cube"},
            "env_variants": {"1": {"body_type": body_type, "shape": compound}},
        }
    boundary = {
        "shape_type": "Mesh",
        "fpath": "meshes/piece.obj",
        "collision": {"approximation": "sdf", "force_sdf": False},
    }
    obj["particle_collision_shape"] = deepcopy(boundary)
    if body_type == "dynamic":
        obj["attrs"] = {"mass_props": {"mass": 1.0, "inertia": np.eye(3).tolist()}}
    if variant:
        obj["env_variants"]["1"]["particle_collision_shape"] = deepcopy(boundary)
        if body_type == "dynamic":
            obj["env_variants"]["1"]["attrs"] = deepcopy(obj["attrs"])
    entries = (
        [{"uid": "group", "rigid_objects": {"piece": obj}}]
        if collection == "rigid_object_group"
        else [obj]
    )
    cfg = config_to_cfg(
        {
            "id": "EmbodiedEnv-v1",
            "physics": "newton",
            "env": {},
            "robot": {"uid": "robot"},
            collection: entries,
        },
        manager_modules=DEFAULT_MANAGER_MODULES,
    )
    parsed = getattr(cfg, collection)[0]
    if collection == "rigid_object_group":
        parsed = parsed.rigid_objects["piece"]
    from embodichain.lab.sim.spawn.descriptors import rigid_desc_from_cfg

    descriptor, _ = rigid_desc_from_cfg(parsed, newton_solver_type="dexuni")
    assert descriptor.collisions[-1].file_path == str(path)
    if variant:
        parsed = parsed.env_variants[1]
        descriptor = descriptor.env_variants[1]
    assert parsed.shape.parts[0].shape.fpath == str(path)
    assert parsed.particle_collision_shape.fpath == str(path)
    assert descriptor.collisions[-1].file_path == str(path)


@pytest.mark.parametrize("owner", ["inline", "environment", "scene"])
def test_fluid_point_files_resolve_from_declaration_owner(
    owner: str, tmp_path: Path
) -> None:
    physical_dir = tmp_path / "physical"
    physical_dir.mkdir()
    points = np.array([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0]], dtype=np.float32)
    np.savez(physical_dir / "water.npz", positions=points)
    fluid = {"uid": "water", "spawn": {"kind": "points", "file_path": "water.npz"}}
    config = {
        "id": "EmbodiedEnv-v1",
        "physics": "newton",
        "env": {},
        "robot": {"uid": "robot"},
    }
    source_path = tmp_path / "task.yaml"
    if owner == "inline":
        config["fluid_object"] = [fluid]
        source_path = physical_dir / "task.yaml"
    else:
        component = {"simulation": {"fluid_object": [fluid]}}
        if owner == "environment":
            component.update(environment_id="fluid_test", physics="newton", env={})
            del config["physics"], config["env"]
        else:
            component["scene_id"] = "fluid_test"
        save_config(physical_dir / "component.yaml", component)
        config[owner] = {"component": "physical/component.yaml"}

    cfg = config_to_cfg(
        config, manager_modules=DEFAULT_MANAGER_MODULES, source_path=source_path
    )

    spawn = cfg.fluid_object[0].spawn
    assert spawn.file_path == str(physical_dir / "water.npz")
    np.testing.assert_array_equal(spawn.sample(0.01), points)
    assert fluid["spawn"]["file_path"] == "water.npz"


@pytest.mark.parametrize("owner", ["inline", "environment", "scene"])
def test_material_point_volume_is_declared_through_gym_scene(owner, tmp_path):
    """Preserve the volume discriminator and material model through Gym setup."""
    from unittest.mock import Mock

    from embodichain.lab.gym.envs.embodied_env import EmbodiedEnv
    from embodichain.lab.sim.cfg import MaterialPointModelCfg, VolumeDeformableObjectCfg

    declaration = {
        "uid": "granules",
        "deformable_type": "volume",
        "particle_radius": 0.005,
        "model": {
            "kind": "material_point",
            "sampling": {"kind": "points", "points": [[0.0, 0.0, 0.1]]},
            "physics": {"particle_masses": 0.001},
        },
    }
    config = {
        "id": "EmbodiedEnv-v1",
        "physics": "newton",
        "env": {},
        "robot": {"uid": "robot"},
    }
    if owner == "inline":
        config["deformable_object"] = [declaration]
    else:
        component = {"simulation": {"deformable_object": [declaration]}}
        if owner == "environment":
            component.update(environment_id="material_points", physics="newton", env={})
            del config["physics"], config["env"]
        else:
            component["scene_id"] = "material_points"
        save_config(tmp_path / "component.yaml", component)
        config[owner] = {"component": "component.yaml"}

    cfg = config_to_cfg(
        config,
        manager_modules=DEFAULT_MANAGER_MODULES,
        source_path=tmp_path / "task.yaml",
        _register_env=False,
    )
    (volume,) = cfg.deformable_object
    assert isinstance(volume, VolumeDeformableObjectCfg)
    assert isinstance(volume.model, MaterialPointModelCfg)
    assert volume.uid == declaration["uid"]
    assert volume.model.physics == declaration["model"]["physics"]
    (serialized,) = cfg.to_dict()["deformable_object"]
    restored = VolumeDeformableObjectCfg.from_dict(serialized)
    assert restored.model == volume.model
    env = SimpleNamespace(cfg=cfg, sim=Mock())
    EmbodiedEnv._setup_interactive_objects(env)
    env.sim.add_deformable_object.assert_called_once_with(volume)


def test_environment_component_loads_deformable_connections(tmp_path):
    from unittest.mock import Mock, call
    from embodichain.lab.gym.envs import EmbodiedEnv
    from embodichain.lab.sim.cfg import (
        DeformableAttachmentCfg,
        ParticleCurveDriveCfg,
        ParticleSeamReleaseCfg,
    )

    save_config(
        tmp_path / "physical.yaml",
        {
            "environment_id": "sewn_panel",
            "physics": "newton",
            "env": {},
            "simulation": {
                "deformable_attachment": [
                    {
                        "uid": "zip",
                        "source": "panel",
                        "target": "panel",
                        "particles": [3, 1],
                        "target_particles": [4, 2],
                    }
                ],
                "particle_seam_release": [{"uid": "release", "attachment": "zip"}],
                "particle_curve_drive": [
                    {
                        "uid": "drive",
                        "source": "panel",
                        "target": "slider",
                        "particle_curves": ["rail"],
                        "body_points": [[0.0, 0.0, 0.0]],
                    }
                ],
            },
        },
    )
    cfg = config_to_cfg(
        {
            "id": "EmbodiedEnv-v1",
            "robot": {"uid": "robot"},
            "environment": {"component": "physical.yaml"},
        },
        manager_modules=DEFAULT_MANAGER_MODULES,
        source_path=tmp_path / "task.yaml",
        _register_env=False,
    )
    assert isinstance(cfg.deformable_attachment[0], DeformableAttachmentCfg)
    assert cfg.deformable_attachment[0].particles == [3, 1]
    assert isinstance(cfg.particle_seam_release[0], ParticleSeamReleaseCfg)
    assert cfg.particle_seam_release[0].attachment == "zip"
    assert isinstance(cfg.particle_curve_drive[0], ParticleCurveDriveCfg)
    assert cfg.particle_curve_drive[0].particle_curves == ["rail"]
    host = Mock(cfg=cfg, _physical_replay=None)
    EmbodiedEnv._prepare_scene(host)
    host.sim.add_deformable_attachment.assert_called_once_with(
        cfg.deformable_attachment[0]
    )
    assert host.sim.add_deformable_control.call_args_list == [
        call(cfg.particle_seam_release[0]),
        call(cfg.particle_curve_drive[0]),
    ]


@pytest.mark.parametrize("source", [False, True], ids=["model", "usd-source"])
def test_deformable_mesh_path_resolves_from_environment_component(tmp_path, source):
    """Resolve a model mesh or a singleton USD source from its component."""
    from embodichain.lab.sim.cfg import TriangleSurfaceModelCfg

    physical = tmp_path / "physical"
    physical.mkdir()
    if source:
        mesh = physical / "surface.usda"
        mesh.write_text("#usda 1.0\n", encoding="utf-8")
        geometry = {"source": {"file_path": "./surface.usda"}}
    else:
        mesh = physical / "surface.obj"
        mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
        geometry = {
            "model": {
                "kind": "triangle_surface",
                "shape": {"shape_type": "Mesh", "fpath": "./surface.obj"},
            }
        }
    save_config(
        physical / "env.yaml",
        {
            "environment_id": "surface_sample",
            "physics": "newton",
            "env": {},
            "simulation": {
                "deformable_object": [
                    {
                        "uid": "cloth",
                        "deformable_type": "surface",
                        **geometry,
                    }
                ]
            },
        },
    )
    cfg = config_to_cfg(
        {
            "id": "EmbodiedEnv-v1",
            "robot": {"uid": "robot"},
            "environment": {"component": "physical/env.yaml"},
        },
        manager_modules=DEFAULT_MANAGER_MODULES,
        source_path=tmp_path / "task.yaml",
        _register_env=False,
    )
    (cloth,) = cfg.deformable_object
    if source:
        assert cloth.source.file_path == str(mesh)
    else:
        assert isinstance(cloth.model, TriangleSurfaceModelCfg)
        assert cloth.model.shape.fpath == str(mesh)


def test_config_to_cfg_loads_render_only_objects():
    """The production Gym loader keeps visuals outside the physical registries."""
    from embodichain.lab.sim.cfg import VisualObjectCfg
    from embodichain.lab.sim.shapes import CubeCfg

    config = {
        "id": "EmbodiedEnv-v1",
        "physics": "default",
        "env": {},
        "robot": {"uid": "robot"},
        "visual_object": [
            {"uid": "prop", "shape": {"shape_type": "Cube", "size": [0.2, 0.3, 0.4]}}
        ],
    }
    cfg = config_to_cfg(config, manager_modules=DEFAULT_MANAGER_MODULES)
    assert isinstance(cfg.visual_object[0], VisualObjectCfg)
    assert isinstance(cfg.visual_object[0].shape, CubeCfg)
    assert not cfg.rigid_object
    assert not cfg.background


def test_config_to_cfg_resolves_usd_source_files(monkeypatch, tmp_path):
    from embodichain.lab.sim.cfg import UsdSourceCfg

    monkeypatch.setattr(
        "embodichain.data.get_data_path", lambda path: str(tmp_path / path)
    )
    config = {
        "id": "EmbodiedEnv-v1",
        "physics": "default",
        "env": {},
        "robot": {"uid": "robot"},
    }
    for key in ("visual_object", "rigid_object", "background", "articulation"):
        config[key] = [
            {
                "uid": key,
                "source": {
                    "file_path": "scene.usda",
                    "source_prim_path": "/World/Asset",
                },
            }
        ]
    cfg = config_to_cfg(config, manager_modules=DEFAULT_MANAGER_MODULES)
    for key in ("visual_object", "rigid_object", "background", "articulation"):
        asset = getattr(cfg, key)[0]
        assert isinstance(asset.source, UsdSourceCfg)
        assert asset.source.file_path == str(tmp_path / "scene.usda")
        assert asset.source.source_prim_path == "/World/Asset"


def test_named_embodiment_selection_precedes_installation_overrides(
    tmp_path: Path,
) -> None:
    """Only declared sections change, including in a component snapshot."""
    selector = {"component": "arm.yaml"}
    component = {
        "embodiment_id": "arm",
        "simulation": {"uid": "standard", "control_parts": {"arm": ["a"]}},
        "sensor": [{"uid": "head"}],
        "skill_profile": {"profile_id": "standard"},
        "variants": {
            "padded": {
                "simulation": {"uid": "padded", "control_parts": {"arm": ["b"]}},
                "skill_profile": {"profile_id": "padded"},
            }
        },
    }

    def resolve(**changes):
        return resolve_gym_components(
            {"embodiment": {**selector, **changes}},
            base_dir=tmp_path,
            component_sources={"arm.yaml": component},
        )

    chosen = resolve(variant="padded", overrides={"uid": "deployed"})
    assert chosen.config["robot"] == {
        "uid": "deployed",
        "control_parts": {"arm": ["b"]},
    }
    assert chosen.config["sensor"] == [{"uid": "head"}]
    assert chosen.embodiment_skill_profile == {"profile_id": "padded"}
    assert resolve().config["robot"]["uid"] == "standard"
    assert resolve(variant="padded").config["robot"]["uid"] == "padded"
    with pytest.raises(ValueError, match="Unknown embodiment variant"):
        resolve(variant="undeclared")
    component["variants"]["padded"]["sensor"] = []
    with pytest.raises(ValueError, match="unsupported fields"):
        resolve(variant="padded")


def test_checkpoint_resource_paths_resolve_from_config_owner(tmp_path, monkeypatch):
    """Prepared robot and manifest paths survive a change of working directory."""
    from embodichain.lab.gym.utils._component_composition import _resolve_gym_components

    owner = tmp_path / "run" / "configs"
    resources = owner / "resources"
    resources.mkdir(parents=True)
    (resources / "robot.urdf").write_text('<robot name="frozen"/>')
    (resources / "part.json").write_text("{}")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    raw = {
        "id": "FrozenAssembly-v1",
        "physics": "newton",
        "robot": {"fpath": "./resources/robot.urdf"},
        "env": {"extensions": {"physical_asset": {"fpath": "./resources/part.json"}}},
    }
    resolved = _resolve_gym_components(raw, base_dir=owner).config
    assert resolved["robot"]["fpath"] == str(resources / "robot.urdf")
    assert resolved["env"]["extensions"]["physical_asset"]["fpath"] == str(
        resources / "part.json"
    )
    assert raw["robot"]["fpath"] == "./resources/robot.urdf"


@pytest.mark.parametrize("field", ["scene_preparation", "resource_export"])
def test_configured_rl_rejects_changed_preparation_or_export(field):
    from copy import deepcopy
    from gymnasium.envs.registration import registry
    from embodichain.lab.gym.utils.gym_utils import _register_configured_rl
    from embodichain.lab.gym.utils.registration import REGISTERED_ENVS

    name = f"ConfigOperationIdentity-{field}-v0"
    config = {
        "id": name,
        "physics": "newton",
        "rl_task": {},
        "env": {field: {"func": "fixture:prepare", "params": {"variant": 1}}},
    }
    try:
        _register_configured_rl(config, 10)
        changed = deepcopy(config)
        changed["env"][field]["params"]["variant"] = 2
        with pytest.raises(ValueError, match="different declaration"):
            _register_configured_rl(changed, 10)
    finally:
        REGISTERED_ENVS.pop(name, None)
        registry.pop(name, None)


def test_recording_only_observation_does_not_expand_policy_rollout_schema():
    config = {
        "sensor": [],
        "env": {
            "observations": {
                "pose": {
                    "mode": "add",
                    "name": "private_pose",
                    "consumers": ["recording"],
                    "extra": {"shape": [7]},
                },
            }
        },
    }
    buffer = init_rollout_buffer_from_config(
        config=config, max_episode_steps=2, batch_size=1, state_dim=3, device="cpu"
    )
    assert "private_pose" not in buffer["obs"]


@pytest.mark.parametrize(
    "consumers",
    [["recording"], "recording", ["evidence"], ["unknown"], ["policy", "policy"]],
)
def test_configured_observation_consumers_decode_and_validate(consumers):
    config = {
        "id": "RawObservation-v1",
        "physics": "default",
        "robot": {"uid": "robot"},
        "env": {
            "observations": {
                "pose": {
                    "func": "get_entity_state",
                    "mode": "add",
                    "name": "cube_pose",
                    "consumers": consumers,
                    "params": {"entity_cfg": {"uid": "cube"}},
                    "extra": {"shape": [7]},
                },
            }
        },
    }
    if consumers == ["recording"]:
        cfg = config_to_cfg(config, manager_modules=DEFAULT_MANAGER_MODULES)
        assert cfg.observations.pose.consumers == ("recording",)
        assert cfg.observations.pose.extra == {"shape": [7]}
        assert cfg.observations.pose.params["entity_cfg"].uid == "cube"
    else:
        with pytest.raises(ValueError, match="Invalid observation consumers"):
            config_to_cfg(config, manager_modules=DEFAULT_MANAGER_MODULES)


@pytest.mark.parametrize("selection", ["cli", "web", "backend"])
def test_web_launcher_preserves_file_view_settings_and_applies_overrides(selection):
    parser = argparse.ArgumentParser()
    add_env_launcher_args_to_parser(parser)
    arguments = ["--web-port", "8766", "--web-fps", "24"]
    if selection == "cli":
        arguments.append("--web")
    args = parser.parse_args(arguments)
    config = {
        "id": "Dummy-v0",
        "physics": "default",
        "visualization": {
            "web": {"width": 640, "height": 360, "fps": 10},
        },
    }
    if selection == "web":
        config["web"] = True
    elif selection == "backend":
        config["visualization"]["backend"] = "dexsim-web"
    merged = merge_args_with_gym_config(args, config)
    if selection == "cli":
        assert merged["headless"]
        assert merged["visualization"]["backend"] == "dexsim-web"
        assert merged["visualization"]["allow_commands"] is False
    assert merged["visualization"]["web"] == {
        "width": 640,
        "height": 360,
        "fps": 24,
        "port": 8766,
    }
    assert "port" not in config["visualization"]["web"]
    assert config["visualization"]["web"]["fps"] == 10


def test_viser_cli_selection_overrides_authored_web_mode():
    parser = argparse.ArgumentParser()
    add_env_launcher_args_to_parser(parser)
    args = parser.parse_args(["--viser"])
    merged = merge_args_with_gym_config(
        args, {"id": "Dummy-v0", "physics": "default", "web": True}
    )
    assert merged["web"] is False
    assert merged["visualization"]["backend"] == "viser"


@pytest.mark.parametrize("owner", ["inline", "environment", "scene"])
def test_gym_declares_fixed_constraints_after_endpoints(
    owner: str, tmp_path: Path
) -> None:
    """Preserve typed link references through component composition and setup."""
    from unittest.mock import Mock
    from embodichain.lab.gym.envs import EmbodiedEnv
    from embodichain.lab.sim.cfg import BodyRefCfg, RigidConstraintCfg

    entry = {
        "uid": "tool",
        "body_a": {"uid": "arm", "link_name": "tip"},
        "body_b": {"uid": "box"},
        "enabled": True,
    }
    config = {
        "id": "EmbodiedEnv-v1",
        "robot": {"uid": "arm"},
        "env": {},
        "physics": "default",
    }
    if owner == "inline":
        config["rigid_constraint"] = [entry]
    else:
        component = {"simulation": {"rigid_constraint": [entry]}}
        if owner == "environment":
            component.update(environment_id="fixed", physics="default", env={})
            del config["physics"], config["env"]
        else:
            component["scene_id"] = "fixed"
        save_config(tmp_path / "fixed.yaml", component)
        config[owner] = {"component": "fixed.yaml"}
    cfg = config_to_cfg(config, source_path=tmp_path / "task.yaml", _register_env=False)
    (joint,) = cfg.rigid_constraint
    assert joint.body_a == BodyRefCfg("arm", "tip")
    assert joint.rigid_object_b_uid == "box"
    assert joint.enabled
    assert RigidConstraintCfg(**cfg.to_dict()["rigid_constraint"][0]) == joint
    host = Mock(cfg=cfg, _physical_replay=None)
    EmbodiedEnv._prepare_scene(host)
    host.sim.add_rigid_constraint.assert_called_once_with(joint)
    host.sim.prepare.assert_not_called()
