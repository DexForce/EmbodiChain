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

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from embodichain.gen_sim.scene_engine.cli import start
from embodichain.gen_sim.scene_engine.pipeline import generate as generation
from embodichain.gen_sim.scene_engine.pipeline import edit as editing
from embodichain.gen_sim.scene_engine.configs import environment


def test_read_scene_engine_env_values_reads_requested_keys(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text('OPENAI_MODEL="test-model"\nUNRELATED_VALUE=ignored\n')
    monkeypatch.setattr(environment, "_SCENE_ENGINE_ENV_PATH", env_path)

    assert environment.read_scene_engine_env_values("OPENAI_MODEL") == {
        "OPENAI_MODEL": "test-model"
    }


def test_read_scene_engine_env_values_reports_missing_keys(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text("OPENAI_MODEL=test-model\n")
    monkeypatch.setattr(environment, "_SCENE_ENGINE_ENV_PATH", env_path)

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        environment.read_scene_engine_env_values("OPENAI_MODEL", "OPENAI_API_KEY")


def test_scene_engine_help_exposes_only_runtime_arguments(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        start.main(["--help"])

    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "--image" in output
    assert "--output_root" in output
    assert "--prompt2scene_scene_z_rotation_degrees" not in output
    assert "--prompt2scene_mesh_x_rotation_degrees" not in output
    assert "--target_body_scale_mode" not in output
    assert "gen_sim/.env" in output
    assert "--config" not in output


@pytest.mark.parametrize(
    "image,edit_prompt,policy",
    [
        ("scene.png", None, None),
        (None, "move the cup", None),
        ("scene.png", "move the cup", "policy.yaml"),
        ("scene.png", None, "policy.yaml"),
    ],
)
def test_scene_engine_main_dispatches_once_with_both_export_options(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    image: str | None,
    edit_prompt: str | None,
    policy: str | None,
) -> None:
    dispatch = Mock()
    monkeypatch.setattr(start, "cli_scene_engine", dispatch)
    output = str(tmp_path / "output")
    argv = ["--output_root", output]
    if image is not None:
        argv.extend(("--image", image))
    if edit_prompt is not None:
        argv.extend(("--edit_prompt", edit_prompt))
    if policy is not None:
        argv.extend(("--scene-randomization-config", policy))

    start.main(argv)

    dispatch.assert_called_once_with(
        image,
        output,
        edit_prompt=edit_prompt,
        scene_z_rotation_degrees=180.0,
        scene_randomization=Path(policy) if policy is not None else None,
    )


def test_scene_engine_cli_forwards_validated_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "scene.png"
    image_path.write_bytes(b"png")
    captured: dict[str, object] = {}

    def generate_scene(
        *,
        image_path: Path,
        output_root: Path,
        scene_z_rotation_degrees: float,
        services=None,
    ) -> None:
        captured["image_path"] = image_path
        captured["output_root"] = output_root
        captured["scene_z_rotation_degrees"] = scene_z_rotation_degrees

    monkeypatch.setattr(generation, "generate_scene_from_image", generate_scene)
    output_root = tmp_path / "output"

    start.cli_scene_engine(
        image_path,
        output_root,
        scene_z_rotation_degrees=180.0,
    )

    assert captured == {
        "image_path": image_path.resolve(),
        "output_root": output_root.resolve(),
        "scene_z_rotation_degrees": 180.0,
    }


def test_scene_export_reviews_articulations_from_the_turned_source_view(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    scene, scene_graph = Mock(), Mock()
    turns: list[float] = []
    exporters: list[dict[str, object]] = []

    class Exporter:
        def __init__(self, **kwargs: object) -> None:
            exporters.append(kwargs)

        def export(self, *, include_delivery: bool) -> None:
            pass

    monkeypatch.setattr(
        generation, "_generate_scene_assets", lambda **_: (scene, scene_graph)
    )
    monkeypatch.setattr(generation, "VisionFacade", lambda *_: Mock())
    monkeypatch.setattr(
        generation,
        "rotate_scene_z_up_world",
        lambda **kwargs: turns.append(kwargs["rotation_degrees"]),
    )
    monkeypatch.setattr(generation, "SceneExporter", Exporter)

    generation.generate_scene_from_image.__wrapped__(
        tmp_path / "scene.png",
        tmp_path / "output",
        scene_z_rotation_degrees=180.0,
        services=None,
    )

    # The exported scene is turned before its articulations are reviewed, so
    # the review needs the same turn to look from the photograph's side.
    assert turns == [180.0]
    assert exporters[0]["scene_z_rotation_degrees"] == 180.0


def test_scene_engine_main_rejects_removed_direct_glb_options(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "scene.png"
    image_path.write_bytes(b"png")
    with pytest.raises(SystemExit) as exc_info:
        start.main(
            [
                "--image",
                str(image_path),
                "--output_root",
                str(tmp_path / "output"),
                "--target_body_scale_mode",
                "preserve",
            ]
        )
    assert exc_info.value.code == 2


def test_scene_engine_main_rejects_legacy_mesh_x_rotation(
    tmp_path: Path,
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        start.main(
            [
                "--output_root",
                str(tmp_path / "output"),
                "--prompt2scene_mesh_x_rotation_degrees",
                "90",
            ]
        )

    assert exc_info.value.code == 2


def test_scene_engine_cli_edits_existing_output_without_an_image(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: dict[str, object] = {}

    def edit_scene(*, output_root: Path, edit_prompt: str, services=None) -> None:
        captured["output_root"] = output_root
        captured["edit_prompt"] = edit_prompt

    monkeypatch.setattr(editing, "edit_scene", edit_scene)
    output_root = tmp_path / "existing_output"

    start.cli_scene_engine(None, output_root, edit_prompt="move the cup right")

    assert captured == {
        "output_root": output_root.resolve(),
        "edit_prompt": "move the cup right",
    }


def test_scene_engine_cli_generates_then_edits_when_both_inputs_exist(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "scene.png"
    image_path.write_bytes(b"png")
    call_order: list[str] = []

    def generate_scene(
        *,
        image_path: Path,
        output_root: Path,
        scene_z_rotation_degrees: float,
        services=None,
    ) -> None:
        call_order.append("generate")

    def edit_scene(*, output_root: Path, edit_prompt: str, services=None) -> None:
        call_order.append("edit")

    monkeypatch.setattr(generation, "generate_scene_from_image", generate_scene)
    monkeypatch.setattr(editing, "edit_scene", edit_scene)

    start.cli_scene_engine(
        image_path,
        tmp_path / "output",
        edit_prompt="move the cup right",
    )

    assert call_order == ["generate", "edit"]


def test_scene_engine_cli_requires_an_image_or_edit_prompt(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="--image, --edit_prompt, or both"):
        start.cli_scene_engine(None, tmp_path / "output")


@pytest.mark.parametrize("image_name", ["missing.png", "scene.gif"])
def test_scene_engine_cli_rejects_invalid_image_inputs(
    tmp_path: Path,
    image_name: str,
) -> None:
    image_path = tmp_path / image_name
    if image_path.suffix == ".gif":
        image_path.write_bytes(b"gif")

    with pytest.raises((FileNotFoundError, ValueError)):
        start.cli_scene_engine(image_path, tmp_path / "output")


@pytest.mark.parametrize(
    "image,options,message",
    [
        (None, {}, "requires --image"),
        ("scene.png", {"edit_prompt": "move the cup"}, "cannot be combined"),
        ("scene.png", {"scene_randomization": {}}, "cannot be combined"),
    ],
)
def test_task_spec_rejects_unsupported_cli_modes_before_generation(
    tmp_path: Path, image: str | None, options: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        start.cli_scene_engine(
            image,
            tmp_path / "output",
            task_spec=tmp_path / "task_spec.json",
            **options,
        )


@pytest.mark.parametrize("has_task_spec", [False, True])
def test_generate_uses_the_task_spec_image_across_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, has_task_spec: bool
) -> None:
    image_path = tmp_path / "image.png"
    source_image = b"original image bytes"
    image_path.write_bytes(source_image)
    source_digest = hashlib.sha256(source_image).hexdigest()
    task_spec = tmp_path / "task_spec.json"
    task_spec.write_text(
        json.dumps(
            {
                "schema_version": "task_spec/v1",
                "inputs": {
                    "instruction": "Press the red button.",
                    "image": {"sha256": source_digest},
                },
                "interpretation": {
                    "references": [
                        {
                            "entities": [
                                {
                                    "id": "evidence_001",
                                    "description": "red button",
                                    "is_articulated": True,
                                }
                            ]
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    segmentation = Mock()
    if has_task_spec:
        segmentation.check_health.side_effect = lambda: image_path.write_bytes(
            b"replacement image bytes"
        )
    monkeypatch.setattr(generation, "VisionFacade", lambda *args: object())
    monkeypatch.setattr(generation, "SegmentationFacade", lambda *args: segmentation)
    monkeypatch.setattr(generation, "GeometryFacade", lambda *args: Mock())
    exporter = Mock()
    monkeypatch.setattr(generation, "SceneExporter", lambda **kwargs: exporter)
    observed: list[tuple[Path, bytes]] = []

    def observe(path: str | Path) -> None:
        observed.append((Path(path), Path(path).read_bytes()))

    def understand(**kwargs):
        task_input = kwargs["task_input"]
        if has_task_spec:
            assert task_input.instruction == "Press the red button."
        else:
            assert task_input is None
        assert [
            (entity.id, entity.description, entity.is_articulated)
            for entity in (task_input.entities if task_input is not None else ())
        ] == ([("evidence_001", "red button", True)] if has_task_spec else [])
        observe(kwargs["image_path"])
        return kwargs["scene"], Mock()

    def refine(**kwargs):
        observe(kwargs["image_path"])
        assert kwargs.get("source_image_audit") == (
            {"source_image": str(image_path), "source_image_sha256": source_digest}
            if has_task_spec
            else None
        )
        return kwargs["scene"]

    monkeypatch.setattr(generation, "understand_scene", understand)
    monkeypatch.setattr(generation, "generate_scene_and_refine", refine)
    generation.generate_scene_from_image(
        image_path,
        tmp_path / "output",
        task_spec=task_spec if has_task_spec else None,
    )

    consumed_path = observed[0][0]
    assert observed == [(consumed_path, source_image)] * 2
    assert consumed_path.name == image_path.name
    if has_task_spec:
        assert consumed_path != image_path and not consumed_path.exists()
        assert image_path.read_bytes() == b"replacement image bytes"
    else:
        assert consumed_path == image_path
    exporter.export.assert_called_once_with(include_delivery=True)
    segmentation.close.assert_called_once_with()


@pytest.mark.parametrize("image,randomization", [(None, None), ("image.png", {})])
def test_generate_rejects_invalid_task_spec_modes_before_clients(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, image, randomization
) -> None:
    def unexpected(*args, **kwargs):
        raise AssertionError("invalid inputs must fail before client setup")

    monkeypatch.setattr(generation, "VisionFacade", unexpected)
    with pytest.raises(ValueError, match="requires an image|cannot be combined"):
        generation.generate_scene_from_image(
            image,
            tmp_path,
            task_spec=tmp_path / "task_spec.json",
            scene_randomization=randomization,
        )
