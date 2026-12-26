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

"""Public GenSim command grammar, compatibility and dependency boundaries."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from embodichain.cli.main import main

pytestmark = pytest.mark.no_sim


@pytest.mark.parametrize(
    "command",
    [
        ["gensim"],
        ["gensim", "services"],
        ["gensim", "asset"],
        ["gensim", "image", "clean-robot"],
        ["gensim", "scene"],
        ["gensim", "task"],
        ["gensim", "asset", "ingest"],
        ["gensim", "asset", "from-blender"],
        ["gensim", "scene", "generate"],
        ["gensim", "scene", "edit"],
        ["gensim", "scene", "expand"],
        ["gensim", "scene", "preview"],
        ["gensim", "task", "plan"],
        ["gensim", "services", "validate"],
        ["gensim", "services", "doctor"],
        ["gensim", "run"],
        ["gensim", "ui"],
        ["asset-engine"],
        ["asset-engine", "generate-mesh"],
        ["asset-engine", "generate-articulation"],
        ["scene-engine"],
        ["task-engine"],
        ["preview-scene"],
        ["scene-randomization"],
    ],
)
def test_help_works_without_site_packages_or_service_configuration(
    command: list[str], tmp_path: Path
) -> None:
    result = subprocess.run(
        [sys.executable, "-S", "-m", "embodichain", *command, "--help"],
        env={
            **os.environ,
            "EMBODICHAIN_MODEL_SERVICES_CONFIG": str(tmp_path / "missing.json"),
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert "usage: embodichain " + " ".join(command) in result.stdout


def test_asset_ingest_and_legacy_command_share_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from embodichain.gen_sim.asset_engine.cli import start

    ingest = Mock()
    monkeypatch.setattr(start, "cli_ingest_single", ingest)
    main(
        [
            "gensim",
            "asset",
            "ingest",
            "--input",
            "raw asset",
            "--output",
            "simready",
            "--category",
            "cup",
        ]
    )
    main(
        [
            "asset-engine",
            "--input_dir",
            "raw asset",
            "--output_root",
            "simready",
            "--category",
            "cup",
        ]
    )
    assert ingest.call_args_list == [(("raw asset", "simready", "cup"),)] * 2


def test_asset_engine_help_lists_generation_commands(
    capsys: pytest.CaptureFixture,
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["asset-engine", "--help"])

    assert exit_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "asset-engine generate-mesh --help" in help_text
    assert "asset-engine generate-articulation --help" in help_text


@pytest.mark.parametrize("package", [False, True], ids=["usd", "usd-and-package"])
def test_asset_engine_routes_mesh_generation_and_reports_run_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
    package: bool,
) -> None:
    from embodichain.gen_sim.asset_engine.pipeline import _generation

    image, mask, output = (
        tmp_path / "source.png",
        tmp_path / "mask.png",
        tmp_path / "run",
    )
    result = SimpleNamespace(
        artifact_path=output / "usd" / "asset.usda",
        manifest_path=output / "run_manifest.json",
        service_calls_path=output / "service_calls.json",
        evidence_path=None,
        package_path=output / "asset_package.zip" if package else None,
    )
    generate = Mock(return_value=result)
    monkeypatch.setattr(_generation, "generate_mesh", generate)

    command = [
        "asset-engine",
        "generate-mesh",
        "--image",
        str(image),
        "--mask",
        str(mask),
        "--output-root",
        str(output),
    ]
    if package:
        command.append("--package")
    main(command)

    generate.assert_called_once_with(image, mask, output, package=package)
    stdout = capsys.readouterr().out
    assert str(result.artifact_path) in stdout
    assert str(result.manifest_path) in stdout
    assert str(result.service_calls_path) in stdout
    assert ("asset_package.zip" in stdout) is package


@pytest.mark.parametrize(
    ("use_image", "package"),
    [(False, False), (True, True)],
    ids=["text-only", "reference-image-and-package"],
)
def test_asset_engine_routes_articulation_and_reports_run_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
    use_image: bool,
    package: bool,
) -> None:
    from embodichain.gen_sim.asset_engine.pipeline import _generation

    prompt = "A wooden cabinet with a hinged door"
    output = tmp_path / "run"
    image = tmp_path / "reference.png" if use_image else None
    evidence = output / "request_evidence.json" if use_image else None
    result = SimpleNamespace(
        artifact_path=output / "asset.usdc",
        manifest_path=output / "run_manifest.json",
        service_calls_path=output / "service_calls.json",
        evidence_path=evidence,
        package_path=output / "asset_package.zip" if package else None,
    )
    generate = Mock(return_value=result)
    monkeypatch.setattr(_generation, "generate_articulation", generate)
    command = [
        "asset-engine",
        "generate-articulation",
        "--prompt",
        prompt,
        "--output-root",
        str(output),
    ]
    if image is not None:
        command.extend(["--image", str(image)])
    if package:
        command.append("--package")

    main(command)

    generate.assert_called_once_with(prompt, output, image_path=image, package=package)
    stdout = capsys.readouterr().out
    assert str(result.artifact_path) in stdout
    assert str(result.manifest_path) in stdout
    assert str(result.service_calls_path) in stdout
    assert ("asset_package.zip" in stdout) is package
    if evidence is not None:
        assert str(evidence) in stdout
    else:
        assert "Request evidence" not in stdout


@pytest.mark.parametrize(
    ("operation", "generate_name", "options"),
    [
        (
            "generate-mesh",
            "generate_mesh",
            ["--image", "source.png", "--mask", "mask.png"],
        ),
        (
            "generate-articulation",
            "generate_articulation",
            ["--prompt", "A hinged cabinet"],
        ),
    ],
)
def test_asset_engine_generation_failure_exits_nonzero(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
    operation: str,
    generate_name: str,
    options: list[str],
) -> None:
    from embodichain.gen_sim.asset_engine.pipeline import _generation

    generate = Mock(side_effect=RuntimeError("Provider failed request job-42"))
    monkeypatch.setattr(_generation, generate_name, generate)

    with pytest.raises(SystemExit) as exit_info:
        main(["asset-engine", operation, *options, "--output-root", "run"])

    assert exit_info.value.code == 1
    captured = capsys.readouterr()
    assert "Provider failed request job-42" in captured.err
    assert not captured.out


@pytest.mark.parametrize(
    "operation,image,prompt",
    [("generate", "scene.png", None), ("edit", None, "move the cup")],
)
def test_scene_operations_preserve_legacy_inputs(
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    image: str | None,
    prompt: str | None,
) -> None:
    from embodichain.gen_sim.scene_engine.cli import start

    dispatch = Mock()
    monkeypatch.setattr(start, "cli_scene_engine", dispatch)
    args = ["gensim", "scene", operation]
    legacy = ["scene-engine", "--output_root", "scene root"]
    if image is not None:
        args += ["--image", image, "--output", "scene root"]
        legacy += ["--image", image]
    if prompt is not None:
        args += ["--scene", "scene root", "--prompt", prompt]
        legacy += ["--edit_prompt", prompt]
    main(args)
    main(legacy)
    assert dispatch.call_count == 2
    for call in dispatch.call_args_list:
        assert call.args == (image, "scene root")
        assert call.kwargs == {
            "edit_prompt": prompt,
            "scene_z_rotation_degrees": 180.0,
            "scene_randomization": None,
        }


def test_scene_generation_accepts_task_spec_json(monkeypatch) -> None:
    from embodichain.gen_sim.scene_engine.cli import start

    dispatch = Mock()
    monkeypatch.setattr(start, "cli_scene_engine", dispatch)
    main(
        [
            "gensim",
            "scene",
            "generate",
            "--image",
            "scene.png",
            "--output",
            "out",
            "--task-spec",
            "task_spec.json",
        ]
    )
    assert dispatch.call_args.kwargs["task_spec"] == Path("task_spec.json")


@pytest.mark.parametrize(
    "command",
    [
        ["gensim", "scene", "randomize"],
        ["gensim", "scene", "generate", "--output", "out"],
        ["gensim", "scene", "edit", "--scene", "out"],
        ["gensim", "asset", "ingest", "--bogus"],
        [
            "gensim",
            "asset",
            "ingest",
            "generate-mesh",
            "--image",
            "source.png",
            "--mask",
            "mask.png",
            "--output-root",
            "run",
        ],
        [
            "asset-engine",
            "generate-mesh",
            "--image",
            "source.png",
            "--output-root",
            "run",
        ],
        ["asset-engine", "generate-articulation", "--output-root", "run"],
        [
            "scene-engine",
            "--output",
            "out",
            "--task-spec",
            "task.json",
        ],
        [
            "scene-engine",
            "--image",
            "scene.png",
            "--output",
            "out",
            "--task-spec",
            "task.json",
            "--edit-prompt",
            "move the cup",
        ],
        [
            "gensim",
            "scene",
            "generate",
            "--image",
            "scene.png",
            "--output",
            "out",
            "--task-spec",
            "task.json",
            "--expansion-config",
            "policy.yaml",
        ],
    ],
)
def test_invalid_operation_fails_before_loading_runtime(command: list[str]) -> None:
    result = subprocess.run(
        [sys.executable, "-S", "-m", "embodichain", *command],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 2, result.stderr
    assert "Traceback" not in result.stderr


def test_ui_launch_uses_the_active_python_and_preserves_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from embodichain.cli import gensim

    launch = Mock()
    monkeypatch.setattr(gensim.os, "execv", launch)
    monkeypatch.setenv("GRADIO_SERVER_NAME", "old-host")
    monkeypatch.setenv("GRADIO_SERVER_PORT", "7000")
    monkeypatch.setenv("PYTHONPATH", "inherited-path")
    main(["gensim", "ui", "--host", "127.0.0.1", "--port", "7861"])
    args = launch.call_args.args
    assert args[0] == sys.executable
    assert args[1][0] == sys.executable
    assert Path(args[1][1]).name == "gradio_app.py"
    assert Path(args[1][1]).is_file()
    assert os.environ["GRADIO_SERVER_NAME"] == "127.0.0.1"
    assert os.environ["GRADIO_SERVER_PORT"] == "7861"
    assert os.environ["PYTHONPATH"].split(os.pathsep) == [
        str(Path(__file__).resolve().parents[2]),
        "inherited-path",
    ]
