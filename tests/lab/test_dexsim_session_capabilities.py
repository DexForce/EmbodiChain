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

"""Capability YAMLs: loading, role binding and the hub calls they expand to."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from embodichain.lab.sim.dexsim_session import capabilities
from embodichain.lab.sim.dexsim_session.capabilities import (
    attach_capability,
    capability_controls,
    load_capability,
)

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/sim/dexsim_session"
PLUGIN = (
    Path(__file__).resolve().parents[2]
    / "embodichain/lab/sim/dexsim_session/dexpilot_plugin/capabilities"
)

_PICK = {
    "schema_version": 1,
    "id": "pick",
    "entrypoint": "pkg.module:Adapter",
    "roles": {"robot": "articulation", "object": "movable_object"},
    "timing": {"physics_dt": 0.005, "sim_steps_per_control": 4},
    "models": {"actor": "actor.onnx"},
    "config": {"target": "$object", "gain": 2.0},
    "commands": {
        "pick": {"skill": "pick_up", "goal": {"object": "$object"}},
        "velocity": {"fields": ["vx", "vy"], "control_key": "command"},
    },
}


def _write(tmp_path, cap, *files):
    for name in files:
        (tmp_path / name).write_bytes(b"")
    path = tmp_path / "capability.yaml"
    path.write_text(yaml.safe_dump(cap))
    return path


def test_load_resolves_files_next_to_the_yaml(tmp_path):
    cap = load_capability(_write(tmp_path, _PICK, "actor.onnx"))
    assert cap["models"] == {"actor": str(tmp_path / "actor.onnx")}
    assert cap["resources"] == {}


@pytest.mark.parametrize(
    "change, error, match",
    [
        ({"schema_version": 2}, ValueError, "schema_version"),
        ({"spec": "policy.yaml"}, ValueError, "exactly one"),
        ({"models": {"actor": "missing.onnx"}}, FileNotFoundError, "missing.onnx"),
    ],
)
def test_load_rejects_invalid_capabilities(tmp_path, change, error, match):
    path = _write(tmp_path, {**_PICK, **change}, "actor.onnx")
    with pytest.raises(error, match=match):
        load_capability(path)


def test_attach_binds_roles_into_the_adapter_config(tmp_path):
    cap = load_capability(_write(tmp_path, _PICK, "actor.onnx"))
    hub = Mock()
    attach_capability(hub, "arm", cap, {"object": "/cube"})
    hub.attach.assert_called_once_with(
        "arm",
        entrypoint="pkg.module:Adapter",
        config={"target": "/cube", "gain": 2.0},
        physics_dt=0.005,
        sim_steps_per_control=4,
        models={"actor": str(tmp_path / "actor.onnx")},
        resources={},
    )


def test_attach_hands_a_spec_to_the_hub_and_keeps_host_drives(tmp_path):
    cap = {k: v for k, v in _PICK.items() if k not in ("entrypoint", "models")}
    cap = load_capability(
        _write(tmp_path, {**cap, "spec": "policy.yaml"}, "policy.yaml")
    )
    hub = Mock()
    attach_capability(hub, "dog", cap, {})
    hub.attach.assert_called_once_with(
        "dog", spec=str(tmp_path / "policy.yaml"), apply_drive_control=False
    )


def test_commands_bind_roles_and_pack_named_values():
    assert capability_controls(_PICK, "pick", {"object": "/cube"}) == {
        "skill": "pick_up",
        "goal": {"object": "/cube"},
    }
    assert capability_controls(_PICK, "velocity", {}, {"vy": 0.1, "vx": 0.4}) == {
        "command": [0.4, 0.1]
    }


@pytest.mark.parametrize(
    "command, bindings, values, match",
    [
        ("lift", {}, None, "unknown command"),
        ("pick", {"cup": "/cup"}, None, "undeclared roles"),
        ("pick", {}, None, "not bound"),
        ("velocity", {}, {"vx": 0.4}, "missing values"),
    ],
)
def test_commands_fail_before_reaching_the_hub(command, bindings, values, match):
    with pytest.raises(KeyError, match=match):
        capability_controls(_PICK, command, bindings, values)


class _Body:
    def __init__(self, center, size):
        self.pose = np.eye(4)
        self.pose[:3, 3] = center
        self.bounds = [
            np.subtract(center, np.divide(size, 2)),
            np.add(center, np.divide(size, 2)),
        ]

    def get_world_pose(self):
        return self.pose

    def get_aabb_attr(self, policy):
        return np.concatenate(self.bounds)


def test_a_support_becomes_the_object_pose_on_its_top_centre(tmp_path, monkeypatch):
    from dexsim.kit.motion_policy import session_control

    cap = {
        **_PICK,
        "roles": {"object": "movable_object", "destination": "support_surface"},
        "commands": {
            "place": {
                "skill": "place",
                "goal": {
                    "object": "$object",
                    "support": "$destination",
                    "clearance": 0.01,
                },
            }
        },
    }
    path = _write(tmp_path, cap, "actor.onnx")
    bodies = {
        "/cube": _Body((0.4, 0.0, 0.3), (0.05, 0.05, 0.05)),
        "/platform": _Body((0.0, 0.5, 0.05), (0.2, 0.2, 0.1)),
    }
    hub = Mock()
    hub.status.return_value = {"controller_id": "ctl_1"}
    monkeypatch.setattr(session_control, "control_hub", lambda context: hub)
    capabilities.run(
        SimpleNamespace(
            scene=SimpleNamespace(get=bodies.__getitem__),
            extensions={capabilities._ATTACHED_KEY: {"arm": ("ctl_1", "pick")}},
        ),
        action="command",
        capability=str(path),
        robot="arm",
        command="place",
        bindings={"object": "/cube", "destination": "/platform"},
    )
    robot, controls = hub.command.call_args.args
    assert robot == "arm" and controls["skill"] == "place"
    assert controls["goal"]["object"] == "/cube"
    target = np.asarray(controls["goal"]["object_pose"])
    # Top face at 0.1 m, half the cube's height above it, plus the clearance.
    np.testing.assert_allclose(target[:3, 3], [0.0, 0.5, 0.1 + 0.025 + 0.01])
    np.testing.assert_allclose(target[:3, :3], np.eye(3))


def test_commands_reach_only_the_capability_that_attached(tmp_path, monkeypatch):
    from dexsim.kit.motion_policy import session_control

    path = _write(tmp_path, _PICK, "actor.onnx")
    hub = Mock()
    hub.attach.return_value = {"controller_id": "ctl_1"}
    hub.status.return_value = {"controller_id": "ctl_1"}
    monkeypatch.setattr(session_control, "control_hub", lambda context: hub)
    context = SimpleNamespace(scene=None, extensions={})
    command = dict(
        capability=str(path),
        robot="arm",
        command="velocity",
        values={"vx": 0.1, "vy": 0.0},
    )
    with pytest.raises(ValueError, match="attached without capability 'pick'"):
        capabilities.run(context, action="command", **command)
    with pytest.raises(ValueError, match="action must be"):
        capabilities.run(context, action="detach", capability=str(path), robot="arm")
    hub.command.assert_not_called()

    capabilities.run(
        context,
        action="attach",
        capability=str(path),
        robot="arm",
        bindings={"object": "/cube"},
    )
    capabilities.run(context, action="command", **command)
    hub.command.assert_called_once_with("arm", {"command": [0.1, 0.0]})
    # A controller attached again under another id no longer matches.
    hub.status.return_value = {"controller_id": "ctl_2"}
    with pytest.raises(ValueError, match="runs ctl_2"):
        capabilities.run(context, action="command", **command)


@pytest.mark.parametrize(
    "name, adapter",
    [
        (PLUGIN / "ur5_pgi_pick_place.yaml", "skills:AtomicSkillAdapter"),
        (EXAMPLES / "rp1_loaded_step_up.yaml", "rp1:RP1ClipAdapter"),
    ],
)
def test_example_capabilities_name_importable_adapters(name, adapter):
    cap = yaml.safe_load(name.read_text())
    module, _, attr = cap["entrypoint"].partition(":")
    assert cap["entrypoint"].endswith(adapter)
    assert isinstance(getattr(import_module(module), attr), type)
    for command in cap.get("commands", {}).values():
        roles = {v[1:] for v in _strings(command) if v.startswith("$")}
        assert roles <= set(cap["roles"])


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


_PLACE = {
    **_PICK,
    "roles": {"object": "movable_object", "destination": "support_surface"},
    "commands": {
        "place": {
            "skill": "place",
            "goal": {"object": "$object", "support": "$destination", "clearance": 0.01},
            "options": {"lift_height": 0.05},
        },
        "velocity": {"fields": ["vx"], "control_key": "command"},
    },
}
_ROLES = {"object": "/cube", "destination": "/platform"}


def test_overrides_merge_into_the_template_and_replace_other_goal_modes():
    merged = capability_controls(
        _PLACE,
        "place",
        _ROLES,
        overrides={
            "goal": {"support_offset": [0.1, 0.0]},
            "options": {"lift_height": 0.1},
        },
    )
    assert merged["goal"] == {
        "object": "/cube",
        "support": "/platform",
        "clearance": 0.01,
        "support_offset": [0.1, 0.0],
    }
    assert merged["options"] == {"lift_height": 0.1}
    pose = np.eye(4).tolist()
    replaced = capability_controls(
        _PLACE, "place", _ROLES, overrides={"goal": {"object_pose": pose}}
    )
    # object_pose gives the target another way: the support keys go.
    assert replaced["goal"] == {"object": "/cube", "object_pose": pose}


@pytest.mark.parametrize(
    "command, values, overrides, error, match",
    [
        ("place", {"lift_height": 0.1}, None, KeyError, "takes no values"),
        ("place", None, {"skill": "pick_up"}, KeyError, "not \\['skill'\\]"),
        ("velocity", {"vx": 0.1}, {"goal": {}}, ValueError, "single-skill"),
    ],
)
def test_commands_reject_values_and_overrides_they_would_ignore(
    command, values, overrides, error, match
):
    with pytest.raises(error, match=match):
        capability_controls(_PLACE, command, _ROLES, values, overrides)


def test_attach_rejects_null_overrides():
    with pytest.raises(ValueError, match="null"):
        attach_capability(
            Mock(), "arm", _PICK, {"object": "/cube"}, {"config": {"gain": None}}
        )


def test_a_dry_run_plans_through_the_adapter_without_commanding(tmp_path, monkeypatch):
    from dexsim.kit.motion_policy import session_control

    path = _write(tmp_path, _PICK, "actor.onnx")
    hub = Mock()
    hub.status.return_value = {"controller_id": "ctl_1"}
    hub.adapter.return_value.plan.return_value = {"planned": False, "error": "far"}
    monkeypatch.setattr(session_control, "control_hub", lambda context: hub)
    context = SimpleNamespace(
        scene=None, extensions={capabilities._ATTACHED_KEY: {"arm": ("ctl_1", "pick")}}
    )
    result = capabilities.run(
        context,
        action="command",
        capability=str(path),
        robot="arm",
        command="pick",
        bindings={"object": "/cube"},
        dry_run=True,
    )
    assert result == {"planned": False, "error": "far"}
    hub.adapter.assert_called_once_with("arm")
    hub.adapter.return_value.plan.assert_called_once_with(
        [{"skill": "pick_up", "goal": {"object": "/cube"}}]
    )
    hub.command.assert_not_called()


def test_describe_lists_the_goal_modes_the_code_uses():
    cap = {
        **_PLACE,
        "commands": {
            **_PLACE["commands"],
            "pick": {
                "skill": "pick_up",
                "goal": {"object": "$object", "grasp_offset": np.eye(4).tolist()},
            },
        },
    }
    place = capabilities.describe_command(cap, "place")["overridable"]
    assert {"support", "support_offset", "yaw", "upright"} <= set(place["goal"])
    assert sorted(capabilities._SUPPORT_GOAL) in place["goal_modes"]
    assert ["object_pose"] in place["goal_modes"]
    pick = capabilities.describe_command(cap, "pick")["overridable"]
    assert ["grasp_offset", "grasp_yaw", "tilt"] in pick["goal_modes"]
    assert "options" in place and "lift_height" in place["options"]
    with pytest.raises(KeyError, match="unknown command"):
        capabilities.describe_command(cap, "lift")


def test_mcp_capabilities_strips_negative_zero(tmp_path):
    pytest.importorskip("mcp.server.mcpserver")
    import json
    from embodichain.mcp.capabilities import _without_negative_zero, create_server

    cleaned = _without_negative_zero({"x": -0.0, "nested": [(-0.0, 1.5, {"y": -0.0})]})
    assert json.dumps(cleaned) == '{"x": 0.0, "nested": [[0.0, 1.5, {"y": 0.0}]]}'

    session = Mock()
    session.invoke.return_value = {"status": "ok", "pose": [-0.0, 0.25, -0.0]}
    server = create_server(session, tmp_path, tmp_path / "data")
    tool = server._tool_manager.get_tool("controller_status")
    result = tool.fn(robot="arm")
    assert json.dumps(result) == '{"status": "ok", "pose": [0.0, 0.25, 0.0]}'
