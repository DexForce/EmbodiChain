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

"""Unit tests for the unified ``embodichain playground`` and ``list-policy`` CLIs."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Iterator
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from embodichain import demo_registry as dr
from embodichain import policy_registry as pr
from embodichain import robot_registry as rr
from embodichain import scene_registry as sr
from embodichain.cli import main as cli
from embodichain.cli import playground as playground_cli
from embodichain.lab.policy.playground import PlaygroundResult
from embodichain.lab.policy.provider import (
    ArtifactStatus,
    PlaygroundRunOptions,
    PreparedArtifacts,
)
from embodichain.lab.policy.scene_session import ScenePlaygroundResult
from embodichain.policy_registry import list_policy_specs

pytestmark = pytest.mark.no_sim


@pytest.fixture(autouse=True)
def isolated_catalogs(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Ensure tests see the official robot & policy catalogs hermetically."""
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
        "embodichain.scenes": [
            metadata.EntryPoint(
                name="official",
                value="embodichain.extensions.scenes._catalog:SCENE_SPECS",
                group="embodichain.scenes",
            )
        ],
        "embodichain.playground_demos": [
            metadata.EntryPoint(
                name="official",
                value="embodichain.extensions.playground._demos:DEMO_PRESETS",
                group="embodichain.playground_demos",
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
    sr.clear_scene_registry_cache()
    sr._MANUAL_SPECS.clear()
    dr.clear_demo_registry_cache()
    dr._MANUAL_SPECS.clear()
    monkeypatch.setattr(rr.metadata, "entry_points", fake_entry_points)
    monkeypatch.setattr(pr.metadata, "entry_points", fake_entry_points)
    monkeypatch.setattr(sr.metadata, "entry_points", fake_entry_points)
    monkeypatch.setattr(dr.metadata, "entry_points", fake_entry_points)
    yield
    dr._MANUAL_SPECS.clear()
    dr.clear_demo_registry_cache()
    sr._MANUAL_SPECS.clear()
    sr.clear_scene_registry_cache()
    pr._MANUAL_SPECS.clear()
    pr.clear_policy_registry_cache()
    rr._robot_specs.cache_clear()


def _write_manifest(tmp_path: Path, *, policy_id: str = "local-g1-demo") -> Path:
    manifest = tmp_path / f"{policy_id}.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "policy_id": policy_id,
                "title": "Local G1 Demo",
                "description": "Manifest policy for CLI testing.",
                "family": "custom",
                "provider_path": "my_pkg.provider:CustomProvider",
                "robot": {"robot_id": "UnitreeG1", "required_dof": 29},
                "runtime": {
                    "physics_backends": ["newton"],
                    "default_physics_backend": "newton",
                    "physics_dt": 0.005,
                    "sim_steps_per_control": 4,
                    "supports_session_attach": True,
                },
                "interface": {
                    "kind": "velocity_command",
                    "execution_mode": "continuous",
                    "default_command": [0.4, 0.0, 0.0],
                    "default_duration_s": 5.0,
                },
                "tags": ["locomotion", "local-test"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return manifest


def test_playground_list_and_list_policy_alias_match(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``playground list`` and ``list-policy`` produce identical catalog views."""
    monkeypatch.setenv("COLUMNS", "120")
    monkeypatch.setenv("NO_COLOR", "1")

    cli.main(["playground", "list", "--robot", "UnitreeG1"])
    out_playground = capsys.readouterr().out

    cli.main(["list-policy", "--robot", "UnitreeG1"])
    out_alias = capsys.readouterr().out

    assert out_playground == out_alias
    assert out_playground.startswith("╭")
    assert "g1-flat-ppo-newton*" in out_playground
    assert "UnitreeG1" in out_playground
    assert "rl_bundle" in out_playground


def test_playground_list_json_filters_and_manifest(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """JSON listing applies filters cleanly and merges local YAML manifests."""
    manifest = _write_manifest(tmp_path)

    cli.main(
        [
            "playground",
            "list",
            "--robot",
            "UnitreeG1",
            "--session-ready",
            "--manifest",
            str(manifest),
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    ids = {item["policy_id"] for item in payload}
    assert "g1-flat-ppo-newton" in ids
    assert "local-g1-demo" in ids
    assert all(item["runtime"]["supports_session_attach"] for item in payload)


def test_catalog_commands_match_cli_and_scene_preparation(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Export only runnable combinations and distinguish local, shared and viewer inputs."""
    cli.main(["playground", "list", "--json"])
    catalog = {
        p["policy_id"]: p["playground"] for p in json.loads(capsys.readouterr().out)
    }
    parser = playground_cli.build_parser()
    for plan in catalog.values():
        for row in plan["launches"]:
            for command in [row["run"], row["offline"], row["cache"], *row["prepare"]]:
                words = shlex.split(command)
                if words[1] == "playground":
                    parser.parse_args(words[2:])
    (h1,) = catalog["dexforce-h1-motion-rwm-dexuni"]["launches"]
    assert h1["mode"] == "headless"
    assert "LAFAN1H1/motion.npz" in h1["dependencies"]
    for policy_id, library, urdf in (
        ("g1-supermimic", "LAFAN1G1", "UnitreeG1Motion/g1_29dof_rev_1_0.urdf"),
        ("rp1-xmimic-v2", "LAFAN1RP1", "RoboPartyRP1/rp1.urdf"),
    ):
        (launch,) = catalog[policy_id]["launches"]
        assert launch["run"] == f"embodichain playground run {policy_id} --headless"
        assert f"{library}/motion.npz" in launch["dependencies"]
        assert urdf in launch["dependencies"]
        assert launch["downloads"] == ["motion_inference"]
    rp = catalog["rp1-partymimic-sparse5"]
    assert {(row["scenario"], row["mode"]) for row in rp["launches"]} == {
        (scene, mode)
        for scene in ("walk", "step-up")
        for mode in ("viewer", "headless")
    }
    assert all("--scenario " + row["scenario"] in row["run"] for row in rp["launches"])
    cli.main(
        ["playground", "info", "microduck-basketball", "--no-cache-check", "--json"]
    )
    ball = json.loads(capsys.readouterr().out)["playground"]
    assert ball == catalog["microduck-basketball"]
    modes = {r["mode"]: r for r in ball["launches"]}
    assert "mjlab" in modes["headless"]["dependencies"]
    assert "motion_lab" not in modes["headless"]["downloads"]
    assert "motion_lab" in modes["viewer"]["downloads"]
    assert modes["viewer"]["prepare"][-1].endswith("motion_lab --prepare-assets")
    for row in catalog["microduck-jump"]["launches"]:
        assert "--checkpoint" in row["run"]
        assert "onnx" not in row["downloads"] and "fallback_onnx" in row["downloads"]


def test_playground_list_ready_invokes_cache_probe(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--ready`` adds readiness column and JSON artifact status."""
    monkeypatch.setenv("COLUMNS", "120")
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr(
        playground_cli,
        "_probe_artifact_status",
        lambda spec, cache_dir=None: {
            "ready": spec.policy_id == "g1-flat-ppo-newton",
            "cache_dir": str(cache_dir or "/tmp/cache"),
            "missing": [] if spec.policy_id == "g1-flat-ppo-newton" else ["model.onnx"],
            "paths": {},
        },
    )

    playground_cli.main(["list", "--robot", "UnitreeG1", "--ready"])
    table = capsys.readouterr().out
    assert "Ready" in table
    assert "yes" in table

    playground_cli.main(["list", "--robot", "ANYmalC", "--ready", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload[0]["artifact_status"]["ready"] is False
    assert payload[0]["artifact_status"]["missing"] == ["model.onnx"]


@pytest.mark.parametrize(
    ("terminal_width", "expected_width"),
    [(40, 80), (80, 80), (100, 100), (140, 120)],
)
def test_playground_table_respects_terminal_width_and_color(
    monkeypatch: pytest.MonkeyPatch,
    terminal_width: int,
    expected_width: int,
) -> None:
    """Policy table fits bounded terminal widths and honors TTY / NO_COLOR."""
    monkeypatch.setattr(
        shutil,
        "get_terminal_size",
        lambda fallback=(120, 24): os.terminal_size((terminal_width, 24)),
    )
    specs = list_policy_specs()
    output = playground_cli._format_policy_table(specs, color=False)
    assert max(len(line) for line in output.splitlines()) <= expected_width

    readiness = {spec.policy_id: {"ready": True} for spec in specs}
    output_ready = playground_cli._format_policy_table(
        specs, readiness=readiness, color=False
    )
    assert max(len(line) for line in output_ready.splitlines()) <= expected_width

    monkeypatch.setattr(sys, "stdout", SimpleNamespace(isatty=lambda: True))
    monkeypatch.delenv("NO_COLOR", raising=False)
    colored = playground_cli._format_policy_table(specs[:1])
    assert "\033[1;36m" in colored
    monkeypatch.setenv("NO_COLOR", "1")
    plain = playground_cli._format_policy_table(specs[:1])
    assert "\033[" not in plain
    assert re.sub(r"\033\[[0-9;]*m", "", colored) == plain


def test_playground_info_text_json_and_incompatibility(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``playground info`` shows binding, timing, DexPilot metadata, and compatibility."""
    monkeypatch.setattr(
        playground_cli,
        "_probe_artifact_status",
        lambda spec, cache_dir=None: ArtifactStatus(
            ready=False, cache_dir=Path("/tmp/cache"), missing=("checkpoint.pt",)
        ).to_dict(),
    )

    cli.main(["playground", "info", "g1-flat-ppo-newton"])
    text = capsys.readouterr().out
    assert "Policy: g1-flat-ppo-newton (default for robot)" in text
    assert "Robot ID: UnitreeG1" in text
    assert "DexPilot Session Attachable: True" in text
    assert "embodichain playground run g1-flat-ppo-newton" in text

    cli.main(
        [
            "playground",
            "info",
            "g1-flat-ppo-newton",
            "--robot",
            "ANYmalC",
            "--json",
        ]
    )
    data = json.loads(capsys.readouterr().out)
    assert data["policy"]["policy_id"] == "g1-flat-ppo-newton"
    assert data["compatibility"]["compatible"] is False
    assert data["compatibility"]["reasons"]


def test_playground_prepare_forwards_selection_and_requires_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``playground prepare`` prepares selected policies and rejects empty invocations."""
    with pytest.raises(SystemExit) as exc_info:
        playground_cli.main(["prepare"])
    assert exc_info.value.code == 2
    assert "Specify at least one" in capsys.readouterr().err

    calls: list[dict[str, Any]] = []

    class FakeComposed:
        def __init__(self, robot_id: str, policy_id: str) -> None:
            self.robot_id = robot_id
            self.policy_id = policy_id

        def prepare_playground(
            self, options: PlaygroundRunOptions
        ) -> PreparedArtifacts:
            cache_dir = options.cache_dir
            calls.append(
                {
                    "robot_id": self.robot_id,
                    "policy_id": self.policy_id,
                    "cache_dir": cache_dir,
                    "revision": options.revision,
                    "offline": options.offline,
                }
            )
            return PreparedArtifacts(
                cache_dir=cache_dir or tmp_path,
                paths={"model": (cache_dir or tmp_path) / "model.pt"},
            )

    import embodichain.lab.policy.composition as composition_mod

    monkeypatch.setattr(
        composition_mod,
        "compose_robot_policy",
        lambda robot, policy=None, **kwargs: FakeComposed(
            robot, policy.policy_id if hasattr(policy, "policy_id") else str(policy)
        ),
    )

    cli.main(
        [
            "playground",
            "prepare",
            "anymal-c-newton-velocity",
            "--cache-dir",
            str(tmp_path),
            "--revision",
            "rev123",
            "--offline",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 1
    assert payload[0]["policy_id"] == "anymal-c-newton-velocity"
    assert calls == [
        {
            "robot_id": "ANYmalC",
            "policy_id": "anymal-c-newton-velocity",
            "cache_dir": tmp_path,
            "revision": "rev123",
            "offline": True,
        }
    ]


@pytest.mark.parametrize(
    ("runtime", "flags"),
    [
        (None, ["--offline"]),
        ("offline: true", []),
        ("auto_prepare: false", []),
        ("auto_prepare: true", ["--no-auto-prepare"]),
    ],
)
def test_offline_run_rejects_uncached_robot_before_preparing_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    runtime: str | None,
    flags: list[str],
) -> None:
    """Resolving the robot preset happens before the native Gym session exists."""
    from embodichain.data import constants, dataset
    from embodichain.extensions.robots.unitree.g1.assets import UnitreeG1Locomotion

    monkeypatch.setattr(constants, "EMBODICHAIN_DEFAULT_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(dataset, "get_data_class", lambda name: UnitreeG1Locomotion)
    monkeypatch.setattr(
        UnitreeG1Locomotion, "__init__", lambda self: pytest.fail("Unexpected download")
    )
    selector = ["g1-supermimic"]
    if runtime is not None:
        config = tmp_path / "playground.yaml"
        config.write_text(
            "schema_version: 1\npolicy: {id: g1-supermimic}\n"
            f"runtime: {{{runtime}}}\n"
        )
        selector = ["--config", str(config)]
    with pytest.raises(SystemExit) as error:
        cli.main(["playground", "run", *selector, "--headless", *flags])
    assert error.value.code == 2
    assert "data download --name UnitreeG1Locomotion" in capsys.readouterr().err


def test_playground_run_forwards_options_and_validates_conflicts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``playground run`` builds PlaygroundRunOptions cleanly and rejects flag conflicts."""
    captured: dict[str, Any] = {}

    def fake_run_playground(**kwargs: Any) -> PlaygroundResult:
        print("simulator startup")
        captured.update(kwargs)
        return PlaygroundResult(
            policy_id="g1-flat-ppo-newton",
            robot_id="UnitreeG1",
            variant=None,
            mode="headless",
            reason="control_steps_reached",
            physics_backend="newton",
            simulation_time=1.0,
            simulation_steps=200,
            control_steps=50,
        )

    import embodichain.lab.policy.playground as playground_mod

    monkeypatch.setattr(playground_mod, "run_playground", fake_run_playground)

    cli.main(
        [
            "playground",
            "run",
            "g1-flat-ppo-newton",
            "--headless",
            "--command",
            "0.8",
            "0.0",
            "0.1",
            "--control-steps",
            "50",
            "--robot-params",
            '{"uid": "g1_custom"}',
            "--policy-params",
            '{"device": "cpu"}',
            "--cache-dir",
            str(tmp_path),
            "--offline",
            "--no-auto-prepare",
            "--json",
        ]
    )
    output = json.loads(capsys.readouterr().out)
    assert output["policy_id"] == "g1-flat-ppo-newton"
    assert output["control_steps"] == 50
    assert captured["policy"] == "g1-flat-ppo-newton"
    assert captured["robot_overrides"] == {"uid": "g1_custom"}
    assert captured["policy_overrides"] == {"device": "cpu"}
    opts = captured["options"]
    assert opts.headless is True
    assert opts.viewer is False
    assert opts.command == (0.8, 0.0, 0.1)
    assert opts.control_steps == 50
    assert opts.offline is True
    assert opts.auto_prepare is False
    assert {"headless", "command", "control_steps", "offline", "auto_prepare"} <= set(
        opts.explicit_fields
    )

    # Explicit default-valued flags are recorded in explicit_fields so they override YAML values.
    captured.clear()
    cli.main(
        [
            "playground",
            "run",
            "g1-flat-ppo-newton",
            "--viewer",
            "--gpu-id",
            "0",
            "--keymap",
            "wasd",
        ]
    )
    explicit_opts = captured["options"]
    assert {"viewer", "gpu_id", "keymap"} <= set(explicit_opts.explicit_fields)

    # Conflicting presentation flags.
    with pytest.raises(SystemExit) as exc_info:
        playground_cli.main(["run", "g1-flat-ppo-newton", "--headless", "--web"])
    assert exc_info.value.code == 2
    assert "--headless cannot be combined" in capsys.readouterr().err

    # Conflicting policy selectors.
    with pytest.raises(SystemExit) as exc_info:
        playground_cli.main(
            ["run", "g1-flat-ppo-newton", "--policy", "anymal-c-newton-velocity"]
        )
    assert exc_info.value.code == 2
    assert "Conflicting policy selectors" in capsys.readouterr().err


def test_playground_list_and_help_keep_heavy_runtimes_unloaded() -> None:
    """Cold discovery via CLI never imports torch, dexsim, lab, or policy providers."""
    root = Path(__file__).resolve().parents[2]
    script = """
import importlib.abc
import sys

class RejectRuntimeImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if (
            fullname == "torch"
            or fullname.startswith("dexsim")
            or fullname.startswith("embodichain.lab")
            or fullname.startswith("embodichain.extensions.playground")
            or fullname.startswith("embodichain.data")
            or (
                fullname.startswith("embodichain.extensions.models.policy.")
                and fullname != "embodichain.extensions.models.policy._catalog"
            )
            or (
                fullname.startswith("embodichain.extensions.robots.")
                and fullname != "embodichain.extensions.robots._catalog"
            )
        ):
            raise AssertionError("Playground CLI imported runtime module: " + fullname)

sys.meta_path.insert(0, RejectRuntimeImports())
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
from embodichain.cli.main import main
main(["playground", "list", "--robot", "UnitreeG1"])
main(["list-policy", "--session-ready", "--json"])
main(["playground", "info", "g1-flat-ppo-newton", "--no-cache-check"])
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
    assert "g1-flat-ppo-newton" in result.stdout
    assert "anymal-c-newton-velocity" in result.stdout
    assert "DexPilot Session Attachable: True" in result.stdout
    assert result.stderr == ""


def test_playground_probe_artifact_status_calls_real_provider_and_maps_extras(
    tmp_path: Path,
) -> None:
    """Real cache probe invokes provider.artifact_status without AttributeError."""
    from embodichain.policy_registry import get_policy_spec

    spec = get_policy_spec("g1-flat-ppo-newton")
    status = playground_cli._probe_artifact_status(spec, cache_dir=tmp_path)
    assert "error" not in status
    assert status["ready"] is False
    assert status["missing"] == ["policies/g1-flat-ppo-newton"]
    assert playground_cli._EXTRA_MODULE_MAP["policy-deploy"] == "onnxruntime"


def test_playground_scene_list_alias_and_info_json(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``playground scene list`` and ``list-scene`` produce identical tables and JSON export."""
    monkeypatch.setenv("COLUMNS", "120")
    monkeypatch.setenv("NO_COLOR", "1")

    cli.main(["playground", "scene", "list", "--interactive"])
    out_scene = capsys.readouterr().out

    cli.main(["list-scene", "--interactive"])
    out_alias = capsys.readouterr().out

    assert out_scene == out_alias
    assert "kitchen-appliance-workcell" in out_scene
    assert "cabinet-storage-workcell" in out_scene
    assert "tabletop-four-bases" in out_scene

    cli.main(
        [
            "playground",
            "scene",
            "info",
            "kitchen-appliance-workcell",
            "--no-cache-check",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["scene"]["scene_id"] == "kitchen-appliance-workcell"
    assert payload["playground"]["schema_version"] == 1
    assert "validate" in payload["playground"]
    assert payload["artifact_status"] is None


def test_playground_demo_info_and_run_dispatch(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Demo info reports assumption invalidation and run --scene/--demo route cleanly."""
    cli.main(
        [
            "playground",
            "demo",
            "info",
            "rp1-carry-step",
            "--scene-params",
            '{"platform_height_m": 0.65}',
            "--json",
        ]
    )
    info = json.loads(capsys.readouterr().out)
    assert info["demo"]["demo_id"] == "rp1-carry-step"
    assert info["validation"]["valid"] is False
    assert info["validation"]["invalidated_assumptions"] == ["platform_height_m"]

    captured: dict[str, Any] = {}

    def fake_run_scene(
        scene: str, *, options: Any = None, **kwargs: Any
    ) -> ScenePlaygroundResult:
        captured["scene"] = scene
        captured["options"] = options
        return ScenePlaygroundResult(
            scene_id=scene,
            kind="hybrid",
            mode="headless",
            physics_backend="newton",
            reason="physics steps reached",
            physics_steps=25,
        )

    monkeypatch.setattr(
        "embodichain.lab.policy.scene_session.run_scene_playground",
        fake_run_scene,
    )
    cli.main(
        [
            "playground",
            "run",
            "--scene",
            "kitchen-appliance-workcell",
            "--headless",
            "--simulate",
            "--steps",
            "25",
            "--json",
        ]
    )
    run_out = json.loads(capsys.readouterr().out)
    assert run_out["scene_id"] == "kitchen-appliance-workcell"
    assert captured["scene"] == "kitchen-appliance-workcell"
    assert captured["options"].simulate is True
    assert captured["options"].steps == 25

    with pytest.raises(SystemExit) as exc_info:
        playground_cli.main(
            ["run", "--scene", "demo-studio", "--demo", "rp1-carry-step"]
        )
    assert exc_info.value.code == 2
    assert "only one of --scene, --gensim, or --demo" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc_info:
        playground_cli.main(["run", "g1-flat-ppo-newton", "--viser"])
    assert exc_info.value.code == 2
    assert "--viser is supported" in capsys.readouterr().err


def test_playground_scene_info_validate_and_export_gensim_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI exposes scene params/regions/presets, contract validation flags, and export-gensim."""
    cli.main(
        ["playground", "scene", "info", "locomotion-terrain-course", "--no-cache-check"]
    )
    info_text = capsys.readouterr().out
    assert "Fingerprint:" in info_text
    assert "Parameters (" in info_text
    assert "Semantic Regions (" in info_text
    assert "Expansion Presets (" in info_text
    assert "Presentation Packs (" in info_text

    export_dir = tmp_path / "locomotion_export"
    cli.main(
        [
            "playground",
            "scene",
            "export-gensim",
            "locomotion-terrain-course",
            "--output",
            str(export_dir),
            "--seed",
            "3",
            "--offline",
            "--json",
        ]
    )
    exported = json.loads(capsys.readouterr().out)
    assert exported["scene_id"] == "locomotion-terrain-course"
    assert exported["editable"] is False
    assert exported["export_mode"] == "portable"
    assert (export_dir / "scene_config.json").is_file()
    assert (export_dir / "scene_graph.json").is_file()
    assert (export_dir / "terrain.npz").is_file()

    cli.main(
        [
            "playground",
            "scene",
            "validate",
            "locomotion-terrain-course",
            "--check-expansion",
            "--check-gym",
            "--check-gensim-export",
            "--offline",
            "--json",
        ]
    )
    val_report = json.loads(capsys.readouterr().out)
    assert val_report["passed"] is True
    checks_by_name = {c["name"]: c for c in val_report["checks"]}
    assert checks_by_name["contract.gym_adapter"]["status"] == "passed"
    assert checks_by_name["contract.expansion"]["status"] == "passed"
    gs_check = checks_by_name["contract.gensim_export_roundtrip"]
    assert gs_check["status"] == "passed"
    assert gs_check["metrics"]["supports_editable_gensim"] == 0.0
    assert gs_check["metrics"]["editable_editor_verified"] == 0.0
    assert "portable" in gs_check["message"]


def test_playground_local_manifest_quickstarts_demo_filters_viser_and_report_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify local manifest quickstarts, demo filters, demo option forwarding, Viser guard, and report guard."""
    import shlex
    import yaml

    # 1. Local scene & demo manifest quickstarts dispatch cleanly through CLI parser.
    scene_manifest = tmp_path / "local_scene.yaml"
    scene_manifest.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "scene_id": "local-test-scene",
                "title": "Local Test Scene",
                "description": "Disposable local scene manifest.",
                "kind": "procedural",
                "provider_path": "embodichain.extensions.scenes.locomotion.terrain_course:LocomotionTerrainCourseSceneProvider",
                "runtime": {
                    "physics_backends": ["default", "newton"],
                    "default_physics_backend": "newton",
                },
                "artifacts": {"source": "unit-test"},
            }
        ),
        encoding="utf-8",
    )
    demo_manifest = tmp_path / "local_demo.yaml"
    demo_manifest.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "demo_id": "local-test-demo",
                "title": "Local Test Demo",
                "description": "Disposable local scene demo manifest.",
                "scene_id": "locomotion-terrain-course",
                "physics_backend": "newton",
                "tags": ["local-only-tag"],
            }
        ),
        encoding="utf-8",
    )

    cli.main(
        [
            "playground",
            "scene",
            "info",
            "--manifest",
            str(scene_manifest),
            "--no-cache-check",
            "--json",
        ]
    )
    scene_info = json.loads(capsys.readouterr().out)
    headless_scene_cmd = next(
        item["run"]
        for item in scene_info["playground"]["launches"]
        if item["mode"] == "headless"
    )

    cli.main(["playground", "demo", "info", "--manifest", str(demo_manifest), "--json"])
    demo_info = json.loads(capsys.readouterr().out)
    headless_demo_cmd = demo_info["playground"]["headless"]

    scene_calls: list[dict[str, Any]] = []
    demo_calls: list[dict[str, Any]] = []

    def fake_run_scene(scene: Any = None, **kwargs: Any) -> ScenePlaygroundResult:
        scene_calls.append({"scene": scene, **kwargs})
        return ScenePlaygroundResult(
            scene_id="local-test-scene",
            kind="procedural",
            mode="headless",
            physics_backend="newton",
            reason="loaded",
        )

    def fake_run_demo(demo: Any = None, **kwargs: Any) -> ScenePlaygroundResult:
        demo_calls.append({"demo": demo, **kwargs})
        return ScenePlaygroundResult(
            scene_id="locomotion-terrain-course",
            kind="procedural",
            mode="headless",
            physics_backend="newton",
            reason="loaded",
        )

    monkeypatch.setattr(
        "embodichain.lab.policy.scene_session.run_scene_playground", fake_run_scene
    )
    monkeypatch.setattr(
        "embodichain.lab.policy.scene_session.run_demo_playground", fake_run_demo
    )

    # Execute generated quickstart commands directly through cli.main (drop leading 'embodichain').
    cli.main(shlex.split(headless_scene_cmd)[1:])
    assert len(scene_calls) == 1
    assert scene_calls[0]["scene"] is None
    assert scene_calls[0]["manifest"] == scene_manifest

    cli.main(shlex.split(headless_demo_cmd)[1:])
    assert len(demo_calls) == 1
    assert demo_calls[0]["demo"] is None
    assert demo_calls[0]["manifest"] == demo_manifest

    # 2. Scene demo run forwards --num-envs, --presentation-pack, and Viser options.
    demo_calls.clear()
    cli.main(
        [
            "playground",
            "run",
            "--demo",
            "local-test-demo",
            "--manifest",
            str(demo_manifest),
            "--viser",
            "--num-envs",
            "2",
            "--presentation-pack",
            "outdoor-studio",
            "--viser-env-ids",
            "1",
            "--viser-fps",
            "3",
            "--viser-image-fps",
            "1",
            "--viser-soft-body-fps",
            "0.5",
        ]
    )
    capsys.readouterr()
    sopts = demo_calls[0]["scene_options"]
    assert sopts.num_envs == 2
    assert sopts.presentation_pack == "outdoor-studio"
    assert sopts.viser_env_ids == [1]
    assert sopts.viser_fps == pytest.approx(3.0)
    assert sopts.viser_image_fps == pytest.approx(1.0)
    assert sopts.viser_soft_body_fps == pytest.approx(0.5)

    # 3. Policy-only demo rejects --viser before launching policy viewer.
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["playground", "run", "--demo", "rp1-carry-step", "--viser"])
    assert exc_info.value.code == 2
    assert "--viser is supported" in capsys.readouterr().err

    # 4. playground demo list applies filters to --manifest-loaded demos.
    cli.main(
        [
            "playground",
            "demo",
            "list",
            "--manifest",
            str(demo_manifest),
            "--scene",
            "kitchen-appliance-workcell",
            "--json",
        ]
    )
    filtered_demos = json.loads(capsys.readouterr().out)
    assert all(item["demo_id"] != "local-test-demo" for item in filtered_demos)

    cli.main(
        [
            "playground",
            "demo",
            "list",
            "--manifest",
            str(demo_manifest),
            "--tag",
            "local-only-tag",
            "--json",
        ]
    )
    matched_demos = json.loads(capsys.readouterr().out)
    assert [item["demo_id"] for item in matched_demos] == ["local-test-demo"]

    # 5. --report resolving to --manifest is rejected before writing (exact and relative paths).
    original_bytes = scene_manifest.read_bytes()
    for report_arg in (
        str(scene_manifest),
        str(scene_manifest.parent / "." / scene_manifest.name),
    ):
        with pytest.raises(SystemExit) as exc_info:
            cli.main(
                [
                    "playground",
                    "scene",
                    "validate",
                    "--offline",
                    "--manifest",
                    str(scene_manifest),
                    "--report",
                    report_arg,
                ]
            )
        assert exc_info.value.code == 2
        assert "--report cannot point to the same path" in capsys.readouterr().err
        assert scene_manifest.read_bytes() == original_bytes
