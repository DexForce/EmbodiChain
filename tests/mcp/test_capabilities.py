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

"""Tests for DexPilot MCP capability discovery, preparation, and execution."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import yaml

from embodichain import policy_registry as pr
from embodichain import robot_registry as rr

pytestmark = pytest.mark.no_sim


@pytest.fixture(autouse=True)
def isolated_catalogs(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Provide official robot & policy entry points hermetically."""
    entries = {
        "embodichain.robots": [
            metadata.EntryPoint(
                name="official",
                value="embodichain.extensions.robots._catalog:ROBOT_CONFIGS",
                group="embodichain.robots",
            )
        ],
        "embodichain.policies": [
            metadata.EntryPoint(
                name="official",
                value="embodichain.extensions.models.policy._catalog:POLICY_SPECS",
                group="embodichain.policies",
            )
        ],
    }

    def fake_entry_points(*, group: str | None = None) -> list[Any]:
        if group is None:
            return [ep for group_eps in entries.values() for ep in group_eps]
        return list(entries.get(group, ()))

    rr._robot_specs.cache_clear()
    pr.clear_policy_registry_cache()
    pr._MANUAL_SPECS.clear()
    monkeypatch.setattr(rr.metadata, "entry_points", fake_entry_points)
    monkeypatch.setattr(pr.metadata, "entry_points", fake_entry_points)
    yield
    pr._MANUAL_SPECS.clear()
    pr.clear_policy_registry_cache()
    rr._robot_specs.cache_clear()


PLUGIN_CAPS = (
    Path(__file__).resolve().parents[2]
    / "embodichain/lab/sim/dexsim_session/dexpilot_plugin/capabilities"
)


def _call_tool(server: Any, name: str, arguments: dict[str, Any] | None = None) -> Any:
    """Invoke a registered MCPServer tool synchronously and decode JSON/structured payload."""
    result = asyncio.run(server.call_tool(name, arguments or {}))
    if hasattr(result, "structured_content") and result.structured_content is not None:
        structured = result.structured_content
        if isinstance(structured, dict) and "result" in structured:
            return structured["result"]
        return structured
    if hasattr(result, "content"):
        blocks = result.content
    elif isinstance(result, tuple):
        content, structured = result
        if isinstance(structured, dict) and "result" in structured:
            return structured["result"]
        if structured is not None:
            return structured
        blocks = content
    else:
        blocks = result
    texts = [getattr(b, "text", None) for b in blocks if getattr(b, "text", None)]
    if len(texts) == 1:
        try:
            return json.loads(texts[0])
        except json.JSONDecodeError:
            return texts[0]
    return [json.loads(t) for t in texts]


def test_list_capabilities_merges_yaml_and_policy_registry_with_filters(
    tmp_path: Path,
) -> None:
    """MCP server exposes both directory YAMLs and session-attachable registry policies."""
    pytest.importorskip("mcp.server")
    from embodichain.mcp.capabilities import create_server

    session = Mock()
    server = create_server(session, PLUGIN_CAPS, tmp_path / "data")

    all_caps = _call_tool(server, "list_capabilities")
    by_id = {cap["id"]: cap for cap in all_caps}

    # Bundled capability YAMLs
    assert "fr3_hand_pick_place" in by_id
    assert by_id["fr3_hand_pick_place"]["robot_id"] == "Franka"
    assert by_id["fr3_hand_pick_place"]["family"] == "atomic_skill"
    assert by_id["fr3_hand_pick_place"]["execution_mode"] == "episodic"
    assert by_id["fr3_hand_pick_place"]["supports_dry_run"] is True
    assert "ur5_pgi_pick_place" in by_id

    # Registry-discovered session-attachable policies
    assert "g1-flat-ppo-newton" in by_id
    g1 = by_id["g1-flat-ppo-newton"]
    assert g1["robot_id"] == "UnitreeG1"
    assert g1["family"] == "rl_bundle"
    assert g1["execution_mode"] == "continuous"
    assert g1["needs_prepare"] is True
    assert g1["source"] == "policy_registry"

    assert "anymal-c-newton-velocity" in by_id
    assert "microduck-walking" in by_id
    # RP1 registry entry is not advertised as session-ready without reference resources;
    # the bundled rp1_loaded_step_up capability owns self-preparing RP1 step-up.
    assert "rp1-partymimic-sparse5" not in by_id
    assert "rp1_loaded_step_up" in by_id
    assert by_id["rp1_loaded_step_up"]["robot_id"] == "RoboPartyRP1"

    # Filtering by robot_id / variant / family
    g1_only = _call_tool(server, "list_capabilities", {"robot_id": "UnitreeG1"})
    assert [c["id"] for c in g1_only] == ["g1-flat-ppo-newton"]

    rp1_only = _call_tool(server, "list_capabilities", {"robot_id": "RoboPartyRP1"})
    assert [c["id"] for c in rp1_only] == ["rp1_loaded_step_up"]

    fr3_only = _call_tool(
        server, "list_capabilities", {"robot_id": "Franka", "variant": "fr3"}
    )
    assert [c["id"] for c in fr3_only] == ["fr3_hand_pick_place"]

    rl_only = _call_tool(server, "list_capabilities", {"family": "rl_bundle"})
    assert [c["id"] for c in rl_only] == ["g1-flat-ppo-newton"]

    # Disabling registry discovery exposes only directory YAMLs.
    yaml_only_server = create_server(
        session, PLUGIN_CAPS, tmp_path / "data", include_registry=False
    )
    yaml_ids = {c["id"] for c in _call_tool(yaml_only_server, "list_capabilities")}
    assert {"fr3_hand_pick_place", "ur5_pgi_pick_place"} <= yaml_ids
    assert "g1-flat-ppo-newton" not in yaml_ids


def test_prepare_and_execute_continuous_registry_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Registry policies require prepare first, then execute over a finite step horizon."""
    pytest.importorskip("mcp.server")
    from mcp.server.mcpserver.exceptions import ToolError

    from embodichain.mcp import capabilities as mcp_caps

    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "policy_cache"
    session = Mock()

    def fake_invoke(module: str, **kwargs: Any) -> dict[str, Any]:
        if module == mcp_caps._CONTROL:
            if kwargs["action"] == "status" and kwargs.get("robot") is None:
                return {"physics_dt": 0.005}
            if kwargs["action"] == "step":
                return {"steps": kwargs["steps"]}
            if kwargs["action"] == "status" and kwargs.get("robot") == "/g1":
                return {"adapter_report": {"state": "running", "metrics": {"vel": 0.5}}}
        return {"ok": True, "module": module, "kwargs": kwargs}

    session.invoke.side_effect = fake_invoke

    server = mcp_caps.create_server(
        session,
        tmp_path / "empty_caps",
        data_dir,
        policy_cache_dir=cache_dir,
    )

    # Unprepared registry policy cannot be attached or executed yet.
    with pytest.raises(ToolError, match="needs prepare_capability first"):
        _call_tool(
            server,
            "attach_capability",
            {"capability": "g1-flat-ppo-newton", "robot": "/g1"},
        )
    with pytest.raises(ToolError, match="needs prepare_capability first"):
        _call_tool(
            server,
            "execute_capability",
            {"capability": "g1-flat-ppo-newton", "robot": "/g1"},
        )

    recorded_cmds: list[list[str]] = []

    def fake_subprocess_run(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        recorded_cmds.append(cmd)
        out_dir = Path(cmd[4])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "g1-flat-ppo-newton.yaml").write_text(
            yaml.safe_dump(
                {
                    "schema_version": 1,
                    "id": "g1-flat-ppo-newton",
                    "robot_id": "UnitreeG1",
                    "family": "rl_bundle",
                    "execution_mode": "continuous",
                    "default_duration_s": 5.0,
                    "entrypoint": "embodichain.extensions.models.policy.flat_velocity_rl:FlatVelocityRLSessionAdapter",
                    "roles": {"robot": "articulation"},
                    "commands": {
                        "velocity": {
                            "fields": ["vx", "vy", "yaw_rate"],
                            "control_key": "command",
                        }
                    },
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(mcp_caps.subprocess, "run", fake_subprocess_run)

    prep = _call_tool(
        server,
        "prepare_capability",
        {"capability": "g1-flat-ppo-newton", "device": "cpu"},
    )
    assert prep["capability"] == "g1-flat-ppo-newton"
    assert prep["source"] == "policy_registry"
    assert recorded_cmds[0][1:4] == [
        "-m",
        "embodichain.lab.policy._prepare_capability",
        "g1-flat-ppo-newton",
    ]
    assert "--cache-dir" in recorded_cmds[0]

    # Prepared YAML in data_dir supersedes registry summary and clears needs_prepare.
    g1_list = _call_tool(server, "list_capabilities", {"robot_id": "UnitreeG1"})
    assert len(g1_list) == 1
    assert "needs_prepare" not in g1_list[0]

    # Continuous execute_capability computes finite steps (2.0s / 0.005s = 400) without until="controllers_idle".
    result = _call_tool(
        server,
        "execute_capability",
        {
            "capability": "g1-flat-ppo-newton",
            "robot": "/g1",
            "command": "velocity",
            "values": {"vx": 0.6, "vy": 0.0, "yaw_rate": 0.0},
            "duration_s": 2.0,
        },
    )
    assert result["execution_mode"] == "continuous"
    assert result["steps"] == 400

    step_calls = [
        call.kwargs
        for call in session.invoke.call_args_list
        if call.args == (mcp_caps._CONTROL,) and call.kwargs.get("action") == "step"
    ]
    assert len(step_calls) == 1
    assert step_calls[0]["steps"] == 400
    assert "until" not in step_calls[0]


def test_execute_episodic_capability_waits_for_controllers_idle_and_checks_outcome(
    tmp_path: Path,
) -> None:
    """Episodic capabilities step until controllers_idle and flag grasped=False as failed."""
    pytest.importorskip("mcp.server")
    from embodichain.mcp import capabilities as mcp_caps

    session = Mock()

    def fake_invoke(module: str, **kwargs: Any) -> dict[str, Any]:
        if module == mcp_caps._CONTROL:
            if kwargs["action"] == "status" and kwargs.get("robot") is None:
                return {"physics_dt": 0.005}
            if kwargs["action"] == "step":
                return {"steps": 120}
            if kwargs["action"] == "status" and kwargs.get("robot") == "/fr3":
                return {
                    "adapter_report": {
                        "state": "done",
                        "outcome": {"grasped": False, "distance": 0.09},
                    }
                }
        return {"ok": True}

    session.invoke.side_effect = fake_invoke

    server = mcp_caps.create_server(
        session, PLUGIN_CAPS, tmp_path / "data", include_registry=False
    )
    result = _call_tool(
        server,
        "execute_capability",
        {
            "capability": "fr3_hand_pick_place",
            "robot": "/fr3",
            "command": "pick",
            "bindings": {"object": "/cube"},
            "max_steps": 5000,
        },
    )
    assert result["execution_mode"] == "episodic"
    assert result["state"] == "failed"
    assert result["outcome"]["grasped"] is False

    step_calls = [
        call.kwargs
        for call in session.invoke.call_args_list
        if call.args == (mcp_caps._CONTROL,) and call.kwargs.get("action") == "step"
    ]
    assert step_calls == [
        {"action": "step", "dt": 0.005, "steps": 5000, "until": "controllers_idle"}
    ]


def test_execute_capability_propagates_control_hub_failures_and_finite_horizon_without_busy(
    tmp_path: Path,
) -> None:
    """ControlHub failed/paused states propagate without silent 'done', and finite
    episodic adapters without busy() step to their declared horizon."""
    pytest.importorskip("mcp.server")
    from embodichain.mcp import capabilities as mcp_caps

    caps_dir = tmp_path / "caps"
    caps_dir.mkdir()
    (caps_dir / "vel_policy.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "id": "vel_policy",
                "execution_mode": "continuous",
                "default_duration_s": 2.0,
                "entrypoint": "pkg:VelAdapter",
                "roles": {"robot": "articulation"},
                "commands": {},
            }
        ),
        encoding="utf-8",
    )
    (caps_dir / "finite_clip.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "id": "finite_clip",
                "execution_mode": "episodic",
                "default_duration_s": 4.0,
                "entrypoint": "pkg:FiniteClipAdapter",
                "roles": {"robot": "articulation"},
                "commands": {},
            }
        ),
        encoding="utf-8",
    )

    # Case 1: Continuous policy fails on tick 0 with adapter_report=None.
    session_fail = Mock()

    def invoke_fail(module: str, **kwargs: Any) -> dict[str, Any]:
        if module == mcp_caps._CONTROL:
            if kwargs["action"] == "status" and kwargs.get("robot") is None:
                return {
                    "physics_dt": 0.005,
                    "controllers": [{"robot": "/g1", "state": "running", "busy": None}],
                }
            if kwargs["action"] == "step":
                return {"steps": 400}
            if kwargs["action"] == "status" and kwargs.get("robot") == "/g1":
                return {
                    "state": "failed",
                    "reason": "ValueError: non-finite link velocity",
                    "control_step": 0,
                    "adapter_report": None,
                    "metrics": {},
                }
        return {"ok": True}

    session_fail.invoke.side_effect = invoke_fail
    server_fail = mcp_caps.create_server(
        session_fail, caps_dir, tmp_path / "data1", include_registry=False
    )
    failed_res = _call_tool(
        server_fail,
        "execute_capability",
        {"capability": "vel_policy", "robot": "/g1", "duration_s": 2.0},
    )
    assert failed_res["state"] == "failed"
    assert failed_res["error"] == "ValueError: non-finite link velocity"
    assert failed_res["control_steps"] == 0

    # Case 2: Finite episodic adapter without busy() (busy=None) steps to declared 4.0s horizon.
    session_finite = Mock()

    def invoke_finite(module: str, **kwargs: Any) -> dict[str, Any]:
        if module == mcp_caps._CONTROL:
            if kwargs["action"] == "status" and kwargs.get("robot") is None:
                return {
                    "physics_dt": 0.005,
                    "controllers": [
                        {"robot": "/duck", "state": "running", "busy": None}
                    ],
                }
            if kwargs["action"] == "step":
                return {"steps": kwargs["steps"]}
            if kwargs["action"] == "status" and kwargs.get("robot") == "/duck":
                return {
                    "state": "paused",
                    "reason": "behavior complete",
                    "control_step": 200,
                    "adapter_report": None,
                    "metrics": {},
                }
        return {"ok": True}

    session_finite.invoke.side_effect = invoke_finite
    server_finite = mcp_caps.create_server(
        session_finite, caps_dir, tmp_path / "data2", include_registry=False
    )
    finite_res = _call_tool(
        server_finite,
        "execute_capability",
        {"capability": "finite_clip", "robot": "/duck"},
    )
    assert finite_res["state"] == "done"
    assert finite_res["steps"] == 800
    assert finite_res["control_steps"] == 200
    step_calls = [
        call.kwargs
        for call in session_finite.invoke.call_args_list
        if call.args == (mcp_caps._CONTROL,) and call.kwargs.get("action") == "step"
    ]
    assert step_calls == [{"action": "step", "dt": 0.005, "steps": 800}]


def test_mcp_capabilities_module_stays_simulation_free() -> None:
    """Importing embodichain.mcp.capabilities must not import torch or embodichain.lab."""
    pytest.importorskip("mcp.server")
    root = Path(__file__).resolve().parents[2]
    script = """
import importlib.abc
import sys

class RejectHeavy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if (
            fullname == "torch"
            or fullname.startswith("embodichain.lab")
            or fullname.startswith("embodichain.data")
        ):
            raise AssertionError("MCP capabilities imported heavy module: " + fullname)

sys.meta_path.insert(0, RejectHeavy())
from importlib import metadata
_EPS = [
    metadata.EntryPoint(
        name="official",
        value="embodichain.extensions.robots._catalog:ROBOT_CONFIGS",
        group="embodichain.robots",
    ),
    metadata.EntryPoint(
        name="official",
        value="embodichain.extensions.models.policy._catalog:POLICY_SPECS",
        group="embodichain.policies",
    ),
]
metadata.entry_points = lambda *, group=None: (
    _EPS if group is None else [ep for ep in _EPS if ep.group == group]
)
import embodichain.mcp.capabilities as cap_mod
from embodichain.policy_registry import list_policy_specs
assert len(list_policy_specs(session_attachable=True)) >= 4
print("OK")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{root}:{root / 'extensions' / 'src'}"
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "OK" in result.stdout
    assert result.stderr == ""
