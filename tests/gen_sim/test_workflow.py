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

"""Cross-engine binding, strict deployment composition and execution receipts."""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest
import trimesh
import yaml

from embodichain.gen_sim._run_config import _RunCfg, _load_run_config
from embodichain.gen_sim._workflow import _run
from embodichain.gen_sim.services import ChatResponse, GenSimServices, GenSimServicesCfg

pytestmark = pytest.mark.no_sim

_ROOT = Path(__file__).resolve().parents[2]


class _ScriptedChat:
    def __init__(self, *responses: dict) -> None:
        self.responses = deque(responses)

    def complete(self, request) -> ChatResponse:
        return ChatResponse(text=json.dumps(self.responses.popleft()))


def _selector(reference: str = "") -> dict:
    return dict(
        kind="scene_ref" if reference else "none",
        step_id="",
        reference=reference,
        quantifier="one",
        count=0,
    )


def _step(**changes) -> dict:
    step = dict(
        id="step_01",
        task_type="E1",
        object=_selector("cube"),
        target=_selector("table"),
        relation="on",
        required_arm="auto",
        transfer_arm="none",
        receive_arm="none",
        orientation_goal="none",
        target_state="none",
        target_setting=0,
        layout="none",
        axis="none",
        direction="none",
        terminal_behavior="none",
        depends_on=[],
    )
    return {**step, **changes}


def _services(
    *,
    missing_object: bool = False,
    required_color: str | None = None,
    step: dict | None = None,
    grounding: dict | None = None,
    plan: dict | None = None,
    terminal_park: list[dict] | None = None,
) -> GenSimServices:
    default_grounding = {
        "objects": [
            dict(
                id="source",
                description="red cube",
                bbox=[100, 200, 300, 500],
                provenance="observed",
            ),
            dict(
                id="table",
                description="table",
                bbox=[100, 100, 900, 900],
                provenance="observed",
            ),
        ],
        "bindings": {"step_01.object": ["source"], "step_01.target": ["table"]},
    }
    default_plan = {
        "nodes": [
            dict(
                id="pick_cube",
                step_id="step_01",
                call=dict(kind="pick", object="source", resources={}),
                depends_on=[],
                semantic=dict(
                    object="source",
                    reference="table",
                    relation="on",
                    intent={"relation": "on"},
                ),
            ),
            dict(
                id="place_cube",
                step_id="step_01",
                call=dict(
                    kind="place", object="source", on="table_surface", resources={}
                ),
                depends_on=["pick_cube"],
                semantic=dict(
                    object="source",
                    reference="table",
                    relation="on",
                    intent={"relation": "on"},
                ),
            ),
        ],
        "requirements": [
            dict(
                id="r1",
                quote="Put the cube on the table",
                node_ids=["pick_cube", "place_cube"],
            )
        ],
    }
    grounding = grounding or default_grounding
    native = {"source": None if missing_object else "cube_native", "table": "table"}
    plan = plan or default_plan
    if required_color is not None:
        grounding["role_properties"] = {"role_001": {"color": required_color}}
        grounding["clauses"] = [
            dict(
                id="required_color",
                quote=required_color,
                target="role_001",
                origin="explicit",
                resolution="resolved",
                constraint={
                    "kind": "role_property",
                    "key": "color",
                    "value": required_color,
                },
            )
        ]
        plan["requirements"][0]["quote"] = f"Put the {required_color} cube on the table"

    typed_intent = {"steps": [step or _step()]}
    if terminal_park is not None:
        typed_intent["terminal_park"] = terminal_park
    return GenSimServices(
        GenSimServicesCfg(),
        injected={
            "task_interpretation": _ScriptedChat(typed_intent, typed_intent),
            "task_image_grounding": _ScriptedChat(
                grounding,
                {
                    "objects": {
                        item["id"]: native[item["id"]] for item in grounding["objects"]
                    },
                    "resources": {"default_primary": "primary_manipulator"},
                },
            ),
            "task_semantic_planning": _ScriptedChat(plan or default_plan),
        },
    )


_SCENE_OBJECTS = (
    ("table", [0.6, 0.04, 0.6], [0.45, 0.0, 0.30], "static"),
    ("cube_native", [0.04, 0.04, 0.04], [0.40, -0.12, 0.34], "dynamic"),
)


def _write_scene(
    root: Path, objects: tuple = _SCENE_OBJECTS, articulations: tuple = ()
) -> None:
    """Write a scene export: (uid, Y-up box extents or mesh, position, body type).

    ``articulations`` adds articulated assets: (uid, USD writer, position).
    """
    export = root / "scene_export"
    export.mkdir(parents=True)
    entries = []
    for uid, extents, position, body_type in objects:
        mesh = (
            extents
            if isinstance(extents, trimesh.Trimesh)
            else trimesh.creation.box(extents)
        )
        mesh.export(export / (uid + ".glb"))
        entries.append(
            dict(
                uid=uid,
                category="table" if uid == "table" else "cube",
                name=uid,
                description=uid,
                shape={"shape_type": "Mesh", "fpath": uid + ".glb"},
                init_pos=position,
                init_rot=[0, 0, 0],
                body_scale=[1, 1, 1],
                body_type=body_type,
                attrs={"mass_props": {"mass": 0.05}},
                max_convex_hull_num=1,
            )
        )
    (export / "scene_config.json").write_text(
        json.dumps(
            dict(
                format="embodichain.scene-export/v1",
                scene_id="test-scene",
                background=entries[:1],
                rigid_object=entries[1:],
                articulation=[
                    dict(
                        uid=uid,
                        category=uid,
                        name=uid,
                        description=uid,
                        fpath=uid + ".usdc",
                        init_pos=position,
                        init_rot=[0, 0, 0],
                        fix_base=True,
                    )
                    for uid, _, position in articulations
                ],
            )
        )
    )
    for uid, write, _ in articulations:
        write(export / (uid + ".usdc"))


@pytest.fixture
def run_cfg(tmp_path: Path) -> _RunCfg:
    image = tmp_path / "input.png"
    Image.new("RGB", (100, 80), "white").save(image)
    runtime = tmp_path / "runtime.yaml"
    runtime.write_text(
        yaml.safe_dump(
            {
                "physics": "default",
                "env": {"sim_steps_per_control": 4},
                "render_cfg": {"renderer": "no-render"},
                "enable_sensor": False,
                "embodiment": {
                    "component": str(
                        _ROOT
                        / "embodichain/extensions/tasks/configs/components/embodiments/franka_panda.yaml"
                    )
                },
                "max_episode_steps": 1000,
            }
        )
    )
    policy = yaml.safe_load(
        (
            _ROOT
            / "embodichain/extensions/tasks/configs/components/execution_policies/motion_gen_verified.yaml"
        ).read_text()
    )
    policy["requires"]["embodiment_contract"] = "single_arm_parallel_gripper"
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text(yaml.safe_dump(policy))
    return _RunCfg(
        image=image,
        instruction="Put the cube on the table",
        output=tmp_path / "run",
        runtime=runtime,
        execution_policy=policy_path,
    )


@pytest.mark.parametrize(
    "binding,expected",
    [({}, 0.02), ({"profile": {}}, 0.02), ({"release_clearance": 0.0}, 0.0)],
)
def test_release_clearance_default_preserves_explicit_contact_placement(
    run_cfg, binding, expected
):
    original = json.loads(json.dumps(binding))
    cfg = _RunCfg(**{**run_cfg.to_dict(), "binding": binding})
    assert cfg.binding["release_clearance"] == expected
    assert binding == original


@pytest.mark.parametrize("success", [True, False])
def test_workflow_generates_binds_and_preserves_actual_execution_verdict(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch, success: bool
) -> None:
    from embodichain.gen_sim.scene_engine.pipeline import generate
    from embodichain.gen_sim import _run_execution
    from embodichain.lab.gym.utils.composition import resolve_gym_components
    from embodichain.lab.task_program.integrations.composition import (
        load_configured_task_program_deployment,
    )

    if not success:
        run_cfg.instruction += " \n"
        run_cfg.task_id = " gensim_task "

    # Exercise raised release and an explicit zero-clearance contact placement;
    # accepting a settled hold is opt-in, so cover both settings.
    clearance = 0.03 if success else 0.0
    run_cfg = _RunCfg(
        **{
            **run_cfg.to_dict(),
            "binding": {
                **run_cfg.binding,
                "release_clearance": clearance,
                "accept_settled_hold": success,
            },
        }
    )

    def generate_scene(image, output, **kwargs):
        assert kwargs.get("task_spec") is None
        _write_scene(output)

    monkeypatch.setattr(generate, "generate_scene_from_image", generate_scene)
    executed = []

    def execute(path: Path, **kwargs) -> dict:
        physical = resolve_gym_components(
            yaml.safe_load(path.read_text()), base_dir=path.parent
        )
        deployment = load_configured_task_program_deployment(
            task_program=physical.config["task_program"],
            skill_profile=physical.embodiment_skill_profile,
            base_dir=path.parent,
        )
        program = deployment.load_program()
        physical.validate_scene_bindings(deployment.scene_binding)
        assert program.instruction == run_cfg.instruction.strip()
        assert (
            deployment.scene_binding["rigid_objects"][0]["simulation_uid"]
            == "cube_native"
        )
        executed.append(path)
        return {
            "status": "succeeded" if success else "failed",
            "completed": success,
            "all_success": success,
            "effect_assurance": "verified",
        }

    monkeypatch.setattr(_run_execution, "_execute_deployment", execute)
    with _services() as services:
        manifest = _run(run_cfg, services=services)
        assert services.get("task_semantic_planning") is not None
    assert len(executed) == 1
    assert manifest["task_id"] == run_cfg.task_id.strip()
    assert manifest["instruction"] == run_cfg.instruction.strip()
    assert manifest["execution_ready"] is True
    assert manifest["status"] == ("succeeded" if success else "failed")
    assert manifest["runtime_evidence_status"] == manifest["status"]
    assert manifest["task_spec_verdict"] == "not_evaluated"
    assert "image_preprocessing" not in manifest["stages"]
    assert (
        manifest["image_sha256"]
        == hashlib.sha256(run_cfg.image.read_bytes()).hexdigest()
    )
    receipt = json.loads((run_cfg.output / "execution_report.json").read_text())
    assert receipt["all_success"] is success
    import re

    def review_payload(path):
        return json.loads(
            re.search(
                r'<script id="graph-data" type="application/json">(.*?)</script>',
                path.read_text(),
                re.S,
            )[1]
        )["review"]

    assert (
        review_payload(run_cfg.output / "task_review.html")["attempt"]["status"]
        == receipt["status"]
    )
    assert (
        review_payload(run_cfg.output / "task" / "semantic_task_graph.html")["attempt"]
        is None
    )
    from embodichain.gen_sim.task_engine._review import write_review

    plan_root = run_cfg.output / "task"
    from embodichain.gen_sim.workflow import load_task_plan, revise_task_plan

    plan = load_task_plan(plan_root)
    graph = json.loads((plan_root / "semantic_task_graph.json").read_text())
    source = json.loads((plan_root / "semantic_graph_validation.json").read_text())[
        "source"
    ]
    proposal = {
        "nodes": [
            dict(
                id=n["id"],
                step_id=n["task_instance_id"],
                call=n["call"],
                depends_on=n["depends_on"],
                semantic=source["annotations"][n["id"]],
            )
            for n in graph["nodes"]
        ],
        "requirements": source["requirements"],
    }
    proposal["nodes"][0]["semantic"]["intent"][
        "description"
    ] = "different deployment intent"
    revised_plan = revise_task_plan(
        plan_root,
        proposal,
        run_cfg.output / "revised-plan",
        expected_spec_digest=plan["spec_digest"],
        expected_graph_digest=plan["semantic_graph_sha256"],
        expected_plan_digest=plan["plan_digest"],
    )
    assert (
        load_task_plan(revised_plan)["semantic_graph_sha256"]
        == plan["semantic_graph_sha256"]
    )
    different_plan = run_cfg.output / "different-plan.html"
    write_review(revised_plan, different_plan, run_cfg.output)
    assert "error" in review_payload(different_plan)["attempt"]

    feedback_path = run_cfg.output / "attempt_feedback.json"
    feedback = json.loads(feedback_path.read_text())
    feedback["attempt_id"] = "stale"
    feedback_path.write_text(json.dumps(feedback))
    alternate = run_cfg.output / "stale-review.html"
    write_review(run_cfg.output / "task", alternate, run_cfg.output)
    assert "error" in review_payload(alternate)["attempt"]
    unbound = json.loads((run_cfg.output / "task/run_manifest.json").read_text())
    assert unbound["execution_ready"] is False
    binding = yaml.safe_load(
        (run_cfg.output / "deployment/integration.yaml").read_text()
    )
    destination = binding["scene_binding"]["rigid_objects"][1]["affordances"][0]
    pose = np.array(destination["object_target_pose"]).reshape(4, 4)
    # Table is 4 cm thick, cube is 4 cm tall; the owner adds its 1 mm landing
    # gap, and an opt-in release clearance lifts only the release pose. The
    # validator still expects the resting pose.
    assert pose[2, 3] == pytest.approx(0.041 + clearance, abs=1e-7)
    program = json.loads((run_cfg.output / "deployment/program.json").read_text())
    (validator,) = program["program"]["items"][1]["validators"]
    assert validator["displacement"][2] == pytest.approx(0.041, abs=1e-7)


def test_unresolved_native_binding_retains_failure_and_never_executes(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch
) -> None:
    from embodichain.gen_sim.scene_engine.pipeline import generate
    from embodichain.gen_sim import _run_execution

    monkeypatch.setattr(
        generate,
        "generate_scene_from_image",
        lambda image, output, **kwargs: _write_scene(output),
    )
    execute = Mock(side_effect=AssertionError("Unbound task executed"))
    monkeypatch.setattr(_run_execution, "_execute_deployment", execute)
    with (
        _services(missing_object=True) as services,
        pytest.raises(ValueError, match="Unresolved"),
    ):
        _run(run_cfg, services=services)
    execute.assert_not_called()
    manifest = json.loads((run_cfg.output / "run_manifest.json").read_text())
    assert (manifest["status"], manifest["stage"], manifest["execution_ready"]) == (
        "failed",
        "binding",
        False,
    )
    assert (run_cfg.output / "task/semantic_task_graph.json").is_file()
    assert (run_cfg.output / "service_calls.json").is_file()


@pytest.mark.parametrize(
    "color,stale_evidence",
    [
        (None, None),
        ("blue", None),
        ("red", None),
        ("red", "mesh"),
        ("red", "deployment_mesh"),
        ("red", "external_buffer"),
        ("red", "external_texture"),
        ("red", "source"),
        ("red", "sha256"),
    ],
)
def test_default_scene_route_enforces_frozen_role_properties(
    run_cfg: _RunCfg,
    monkeypatch: pytest.MonkeyPatch,
    color: str | None,
    stale_evidence: str | None,
) -> None:
    from embodichain.gen_sim.scene_engine.pipeline import generate
    from embodichain.gen_sim import _run_execution

    run_cfg.instruction = "Put the red cube on the table"

    def scene(image, output, **kwargs):
        from embodichain.gen_sim.scene_engine.core.scene import Scene
        from embodichain.gen_sim.scene_engine.core.scene_object import (
            SceneObject,
            ObjectPhysics,
        )
        from embodichain.gen_sim.scene_engine.core.scene_graph import (
            SceneGraph,
            SceneGraphNode,
        )
        from embodichain.gen_sim.scene_engine.pipeline.utils.scene_exporter import (
            SceneExporter,
        )

        _write_scene(output)
        path = output / "scene_export/scene_config.json"
        value = json.loads(path.read_text())
        objects = []
        for entry in [*value["background"], *value["rigid_object"]]:
            mesh_path = path.parent / entry["shape"]["fpath"]
            if entry["uid"] == "cube_native" and color is not None:
                mesh = trimesh.load_mesh(mesh_path, process=False)
                mesh.visual.vertex_colors = (
                    [255, 0, 0, 255] if color == "red" else [0, 0, 255, 255]
                )
                mesh.export(mesh_path)
            x, y, z = entry["init_pos"]
            objects.append(
                SceneObject(
                    id=entry["uid"],
                    kind="table" if entry["uid"] == "table" else "asset",
                    category=entry["category"],
                    name=entry["name"],
                    description="red cube",
                    simready_glb_path=str(mesh_path),
                    pos=[x, z, -y],
                    rot=[0, 0, 0],
                    scale=[1, 1, 1],
                    physics=ObjectPhysics(
                        body_type="kinematic" if entry["uid"] == "table" else "dynamic",
                        attrs=entry["attrs"],
                        max_convex_hull_num=1,
                    ),
                )
            )
        SceneExporter(
            scene=Scene(objects=objects),
            scene_graph=SceneGraph(
                nodes=[
                    SceneGraphNode(object_id="table", parent_id=None),
                    SceneGraphNode(
                        object_id="cube_native", parent_id="table", parent_relation="on"
                    ),
                ]
            ),
            output_root=output,
        ).export()

    if stale_evidence is not None:
        # Reuse an exported workspace, exactly as --scene does, after its proof
        # source, digest or actual deployment mesh has changed.
        prepared = run_cfg.output.parent / "prepared_scene"
        scene(None, prepared)
        config_path = prepared / "scene_export/scene_config.json"
        config = json.loads(config_path.read_text())
        asset = config["rigid_object"][0]
        proof = asset["property_evidence"]["color"]
        mesh_path = config_path.parent / asset["shape"]["fpath"]
        if stale_evidence == "mesh":
            mesh = trimesh.load_mesh(mesh_path, process=False)
            mesh.visual.vertex_colors = [0, 0, 255, 255]
            mesh.export(mesh_path)
        elif stale_evidence == "deployment_mesh":
            # The legacy runtime loads shape.fpath even if mesh_path is present.
            asset["mesh_path"] = asset["shape"]["fpath"]
            blue_path = mesh_path.with_name("deployed-blue.glb")
            blue = trimesh.load_mesh(mesh_path, process=False)
            blue.visual.vertex_colors = [0, 0, 255, 255]
            blue.export(blue_path)
            asset["shape"]["fpath"] = blue_path.relative_to(
                config_path.parent
            ).as_posix()
        elif stale_evidence == "external_buffer":
            import struct

            data = mesh_path.read_bytes()
            size = struct.unpack_from("<I", data, 12)[0]
            document = json.loads(data[20 : 20 + size])
            binary = bytearray(data[28 + size :])
            document["buffers"][0]["uri"] = "colors.bin"
            header = json.dumps(document).encode()
            header += b" " * (-len(header) % 4)
            mesh_path.write_bytes(
                struct.pack(
                    "<4sIIII", b"glTF", 2, 20 + len(header), len(header), 0x4E4F534A
                )
                + header
            )
            # Simulate a pre-fix red proof for this external-buffer GLB.
            proof["sha256"] = hashlib.sha256(mesh_path.read_bytes()).hexdigest()
            buffer = mesh_path.with_name("colors.bin")
            index = document["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"]
            accessor = document["accessors"][index]
            view = document["bufferViews"][accessor["bufferView"]]
            start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
            for row in range(accessor["count"]):
                offset = start + row * view.get("byteStride", 4)
                binary[offset : offset + 4] = bytes([0, 0, 255, 255])
            buffer.write_bytes(binary)
            assert trimesh.load_mesh(mesh_path, process=False).visual.vertex_colors[
                0
            ].tolist() == [0, 0, 255, 255]
        elif stale_evidence == "external_texture":
            import struct
            from PIL import Image

            textured = trimesh.creation.box(extents=[0.04, 0.04, 0.04])
            textured.visual = trimesh.visual.TextureVisuals(
                uv=np.zeros((len(textured.vertices), 2)),
                material=trimesh.visual.material.PBRMaterial(
                    baseColorFactor=[255, 0, 0, 255],
                    baseColorTexture=Image.new("RGB", (2, 2), "blue"),
                ),
            )
            data = textured.export(file_type="glb")
            size = struct.unpack_from("<I", data, 12)[0]
            document = json.loads(data[20 : 20 + size])
            document["images"][0] = {"uri": "blue.png"}
            header = json.dumps(document).encode()
            header += b" " * (-len(header) % 4)
            binary = data[20 + size :]
            mesh_path.write_bytes(
                struct.pack(
                    "<4sIIII",
                    b"glTF",
                    2,
                    20 + len(header) + len(binary),
                    len(header),
                    0x4E4F534A,
                )
                + header
                + binary
            )
            # A pre-fix proof measured the fallback factor while PNG was missing.
            proof["sha256"] = hashlib.sha256(mesh_path.read_bytes()).hexdigest()
            Image.new("RGB", (2, 2), "blue").save(mesh_path.with_name("blue.png"))
            assert (
                trimesh.load_mesh(
                    mesh_path, process=False
                ).visual.material.baseColorTexture
                is not None
            )
        elif stale_evidence == "source":
            other = mesh_path.with_name("other-red.glb")
            other.write_bytes(mesh_path.read_bytes())
            proof["source"] = other.relative_to(config_path.parent).as_posix()
        else:
            proof["sha256"] = "0" * 64
        config_path.write_text(json.dumps(config))
        run_cfg.scene = prepared

    monkeypatch.setattr(generate, "generate_scene_from_image", scene)
    execute = Mock(
        return_value=dict(status="succeeded", completed=True, all_success=True)
    )
    monkeypatch.setattr(_run_execution, "_execute_deployment", execute)
    with _services(required_color="red") as services:
        if color == "red" and stale_evidence is None:
            assert _run(run_cfg, services=services)["execution_ready"] is True
        else:
            expected = (
                "asset_property_unverified"
                if color is None or stale_evidence is not None
                else "asset_property_mismatch"
            )
            with pytest.raises(ValueError, match=expected):
                _run(run_cfg, services=services)
            role_report = json.loads(
                (run_cfg.output / "scene_role_report.json").read_text()
            )
            assert role_report["issues"][0]["role_id"] == "role_001"
            assert "property:color" not in role_report["roles"]["role_001"]["verified"]
    assert execute.call_count == int(color == "red" and stale_evidence is None)


def test_unstructured_role_clause_is_not_covered_by_another_property(
    run_cfg, monkeypatch
):
    from embodichain.gen_sim.scene_engine.pipeline import generate
    from embodichain.gen_sim import _run_execution

    instruction = "Put the red waterproof cube on the table"
    run_cfg.instruction = instruction

    def scene(image, output, **kwargs):
        _write_scene(output)
        path = output / "scene_export/scene_config.json"
        value = json.loads(path.read_text())
        value["rigid_object"][0]["properties"] = {"color": "red", "waterproof": False}
        path.write_text(json.dumps(value))

    monkeypatch.setattr(generate, "generate_scene_from_image", scene)
    execute = Mock(side_effect=AssertionError("Unverified qualifier executed"))
    monkeypatch.setattr(_run_execution, "_execute_deployment", execute)
    with _services(required_color="red") as services:
        grounding = services.get("task_image_grounding").responses[0]
        grounding["clauses"].append(
            dict(
                id="waterproof",
                quote="waterproof",
                target="role_001",
                origin="explicit",
                resolution="pending_binding",
            )
        )
        services.get("task_semantic_planning").responses[0]["requirements"][0][
            "quote"
        ] = instruction
        with pytest.raises(ValueError, match="unverified_instruction_qualifier"):
            _run(run_cfg, services=services)
    execute.assert_not_called()
    plan = json.loads(
        (run_cfg.output / "task/semantic_graph_validation.json").read_text()
    )
    assert {r["clause_id"]: r["status"] for r in plan["qualifier_coverage"]} == {
        "required_color": "covered",
        "waterproof": "unverified",
    }


def test_annotation_change_after_planning_rejects_binding_before_execution(
    run_cfg: _RunCfg,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from embodichain.gen_sim.scene_engine.pipeline import generate
    from embodichain.gen_sim import _run_execution

    def changed_scene(image, output, **kwargs):
        _write_scene(output)
        root = run_cfg.output / "task"
        path = root / "semantic_graph_validation.json"
        value = json.loads(path.read_text())
        annotation = value["source"]["annotations"]["pick_cube"]
        annotation["intent"]["description"] = "revised after planning"
        for binding in value["source"]["bindings"]:
            if binding["node_id"] == "pick_cube":
                binding["value"] = annotation
        path.write_text(json.dumps(value))
        manifest_path = root / "task_plan_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["artifacts"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest_path.write_text(json.dumps(manifest))

    monkeypatch.setattr(generate, "generate_scene_from_image", changed_scene)
    execute = Mock(side_effect=AssertionError("A stale deployment executed"))
    monkeypatch.setattr(_run_execution, "_execute_deployment", execute)
    with (
        _services() as services,
        pytest.raises(ValueError, match="Stale task plan revision"),
    ):
        _run(run_cfg, services=services)
    execute.assert_not_called()
    assert not (run_cfg.output / "deployment").exists()


def _provider_scene(
    root: Path, plan: dict, *, affordances: list[str] | None, properties: dict | None
) -> Path:
    """Use real measured GLB geometry with the v1 provider metadata boundary."""
    _write_scene(root)
    entries = json.loads((root / "scene_export/scene_config.json").read_text())
    package = root / "scene.usdz"
    package.write_bytes(b"provider-package-not-opened-by-static-preflight")
    objects = []
    for entry in [*entries["background"], *entries["rigid_object"]]:
        mesh = root / "scene_export" / entry["shape"]["fpath"]
        item = dict(
            uid=entry["uid"],
            kind="rigid",
            name=entry["name"],
            description=entry["description"],
            category=entry["category"],
            source_prim_path="/Scene/" + entry["uid"],
            mesh_path=mesh.relative_to(root).as_posix(),
            mesh_sha256=hashlib.sha256(mesh.read_bytes()).hexdigest(),
            pose=dict(
                position=entry["init_pos"],
                rotation_euler_xyz_degrees=entry["init_rot"],
                scale=entry["body_scale"],
            ),
            physics=dict(body_type=entry["body_type"], attrs=entry["attrs"]),
        )
        if entry["uid"] == "cube_native":
            if affordances is not None:
                item["affordances"] = affordances
            if properties is not None:
                item["properties"] = properties
        objects.append(item)
    manifest = dict(
        schema_version="embodichain.generated-scene/v1",
        scene_id="provider-scene",
        source={"image_sha256": plan["image_sha256"]},
        requirements_sha256=hashlib.sha256(
            (Path(plan["root"]) / "scene_requirements.json").read_bytes()
        ).hexdigest(),
        coordinates=dict(editable_frame="Y-up", runtime_frame="Z-up", units="m"),
        runtime_asset=dict(
            path=package.name, sha256=hashlib.sha256(package.read_bytes()).hexdigest()
        ),
        objects=objects,
        graph=dict(
            nodes=[dict(object_id=o["uid"], parent_id=None) for o in objects],
            relations=[],
        ),
        artifacts={
            p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [package, *(root / "scene_export").glob("*.glb")]
        },
    )
    (root / "generated_scene.json").write_text(json.dumps(manifest))
    return root


@pytest.mark.parametrize(
    "affordances,color,required_color,expected",
    [
        (None, None, None, "accepted"),
        ([], None, None, "missing_asset_capability"),
        (["graspable", "placeable"], "red", "red", "accepted"),
        (None, "blue", "red", "asset_property_mismatch"),
        (None, None, "red", "asset_property_unverified"),
    ],
)
def test_provider_v1_qualification_preserves_optional_metadata_and_frozen_properties(
    run_cfg: _RunCfg,
    affordances,
    color,
    required_color,
    expected,
) -> None:
    from embodichain.gen_sim.workflow import (
        load_task_plan,
        plan_image_task,
        prepare_task_deployment,
        qualify_task_scene,
    )

    instruction = (
        "Put the cube on the table"
        if required_color is None
        else "Put the red cube on the table"
    )
    with _services(required_color=required_color) as services:
        task = plan_image_task(
            run_cfg.image,
            instruction,
            run_cfg.output.parent / "plan",
            services=services,
        )
        plan = load_task_plan(task)
        scene = _provider_scene(
            run_cfg.output.parent / "provider-scene",
            plan,
            affordances=affordances,
            properties=None if color is None else {"color": color},
        )
        qualification = qualify_task_scene(
            task,
            scene,
            run_cfg.runtime,
            run_cfg.execution_policy,
            run_cfg.output.parent / "qualified",
            services=services,
        )
    report = json.loads((qualification / "scene_qualification.json").read_text())
    assert report["status"] == ("accepted" if expected == "accepted" else "rejected")
    if expected == "accepted":
        assert not report["issues"]
        if affordances is None:
            assert set(report["roles"]["role_001"]["pending"]) == {
                "graspable",
                "placeable",
            }
        deployment = prepare_task_deployment(
            task,
            scene,
            qualification,
            run_cfg.runtime,
            run_cfg.execution_policy,
            run_cfg.output.parent / "prepared",
        )
        assert deployment.is_file()
    else:
        assert report["issues"][0]["code"] == expected


def test_provider_proxy_color_cannot_certify_deployed_usdz(run_cfg: _RunCfg) -> None:
    from pxr import Sdf, Usd, UsdGeom, UsdUtils
    from embodichain.gen_sim.workflow import (
        load_generated_scene,
        load_task_plan,
        plan_image_task,
        qualify_task_scene,
    )
    from embodichain.gen_sim._run_binding import (
        _bind_deployment,
        _load_runtime,
        _physical_generated_scene,
    )

    with _services(required_color="red") as services:
        task = plan_image_task(
            run_cfg.image,
            "Put the red cube on the table",
            run_cfg.output.parent / "plan",
            services=services,
        )
        plan = load_task_plan(task)
        scene = _provider_scene(
            run_cfg.output.parent / "provider-scene",
            plan,
            affordances=None,
            properties={"color": "red"},
        )
        manifest_path = scene / "generated_scene.json"
        manifest = json.loads(manifest_path.read_text())
        obj = next(o for o in manifest["objects"] if o["uid"] == "cube_native")
        proxy_path = scene / obj["mesh_path"]
        proxy = trimesh.load_mesh(proxy_path, process=False)
        proxy.visual.vertex_colors = [255, 0, 0, 255]
        proxy.export(proxy_path)
        obj["mesh_sha256"] = hashlib.sha256(proxy_path.read_bytes()).hexdigest()
        obj["property_evidence"] = {
            "color": dict(
                value="red", source=obj["mesh_path"], sha256=obj["mesh_sha256"]
            )
        }
        # A real blue USD prim is loaded while the correctly hashed proxy is red.
        layer = scene / "blue.usda"
        stage = Usd.Stage.CreateNew(str(layer))
        for item in manifest["objects"]:
            cube = UsdGeom.Cube.Define(stage, item["source_prim_path"])
            cube.CreateDisplayColorAttr([(0.0, 0.0, 1.0)])
        stage.GetRootLayer().Save()
        package = scene / manifest["runtime_asset"]["path"]
        package.unlink()
        assert UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(str(layer)), str(package))
        manifest["runtime_asset"]["sha256"] = hashlib.sha256(
            package.read_bytes()
        ).hexdigest()
        for relative in manifest["artifacts"]:
            manifest["artifacts"][relative] = hashlib.sha256(
                (scene / relative).read_bytes()
            ).hexdigest()
        manifest_path.write_text(json.dumps(manifest))
        verified = load_generated_scene(scene)
        physical = _physical_generated_scene(scene, verified, scene / "copied")
        source = physical["rigid_object"][0]["source"]
        loaded = Usd.Stage.Open(source["file_path"])
        assert UsdGeom.Cube(
            loaded.GetPrimAtPath(source["source_prim_path"])
        ).GetDisplayColorAttr().Get()[0] == (0.0, 0.0, 1.0)
        qualification = qualify_task_scene(
            task,
            scene,
            run_cfg.runtime,
            run_cfg.execution_policy,
            run_cfg.output.parent / "qualified",
            services=services,
        )
    report = json.loads((qualification / "scene_qualification.json").read_text())
    assert report["status"] == "rejected"
    assert report["issues"][0]["code"] == "asset_property_unverified"
    assert "property:color" not in report["roles"]["role_001"]["verified"]
    # Binding must recheck the runtime identity even if bindings were preselected.
    run_cfg.output.mkdir()
    runtime, policy, profile = _load_runtime(run_cfg)
    with pytest.raises(ValueError, match="asset_property_unverified"):
        _bind_deployment(
            run_cfg,
            scene,
            task,
            runtime,
            policy,
            profile,
            services=None,
            expected_plan_digest=plan["plan_digest"],
            generated_scene=verified,
            resolved_bindings=report["bindings"],
        )
    assert not (run_cfg.output / "deployment").exists()


def test_attempt_review_retains_per_environment_evidence(tmp_path: Path) -> None:
    from embodichain.gen_sim.task_engine._review import _attempt
    from embodichain.gen_sim.task_spec import canonical_hash

    identity = dict(
        spec_digest="spec",
        graph_digest="graph",
        plan_digest="plan",
        bundle_digest="bundle",
        scene_digest="scene",
        program_digest="program",
        policy_sha256="policy",
        run_id="run",
        attempt_id="attempt",
    )
    event = dict(
        kind="phase_effect_gate_failed",
        message="env 1 release failed",
        timestamp=2.0,
        env_mask=[False, True],
    )
    report = dict(
        status="failed",
        segments=[
            dict(
                name="place",
                success=False,
                failure_reason="release_failed",
                start_step=0,
                end_step=60,
                active=[False, True],
                successes=[False, False],
                start_steps=[0, 5],
                end_steps=[0, 30],
                failure_reasons=[None, "truncated"],
                metadata={"runtime": {"env_ids": [1], "events": [event]}},
            )
        ],
    )
    feedback = dict(
        schema_version="embodichain.attempt-feedback/v1",
        **identity,
        execution="failed",
        physical_verdict="unavailable",
        execution_report_digest=canonical_hash(report),
    )
    for name, value in {
        "run_manifest": identity,
        "attempt_feedback": feedback,
        "execution_report": report,
    }.items():
        (tmp_path / (name + ".json")).write_text(json.dumps(value))
    result = _attempt(
        {
            "spec_digest": "spec",
            "semantic_graph_sha256": "graph",
            "plan_digest": "plan",
        },
        tmp_path,
        {"place"},
    )
    row = result["calls"]["place"]
    assert row["env_ids"] == [0, 1]
    assert row["failure_reasons"][1] == "truncated"
    assert (row["start_steps"][1], row["end_steps"][1]) == (5, 30)
    assert row["issues"][0]["env_mask"] == [False, True]


def test_run_configuration_resolves_owner_paths_and_cli_overrides(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = run_cfg.image.parent / "job.yaml"
    source.write_text(
        yaml.safe_dump(
            {
                "schema_version": "embodichain.gensim-run/v1",
                "image": "input.png",
                "runtime": "runtime.yaml",
                "execution_policy": "policy.yaml",
                "instruction": run_cfg.instruction,
                "output": "configured-output",
            }
        )
    )
    consumer = source.parent / "consumer"
    consumer.mkdir()
    monkeypatch.chdir(consumer)
    cfg = _load_run_config(argparse.Namespace(config=source, output=Path("cli-output")))
    assert cfg.image == run_cfg.image
    assert cfg.runtime == run_cfg.runtime
    assert cfg.output == consumer / "cli-output"
    data = yaml.safe_load(source.read_text())
    data["unknown"] = True
    source.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="Unsupported"):
        _load_run_config(argparse.Namespace(config=source))


def test_existing_run_is_not_overwritten(run_cfg: _RunCfg) -> None:
    run_cfg.output.mkdir()
    marker = run_cfg.output / "keep.txt"
    marker.write_text("existing run")
    with _services() as services, pytest.raises(FileExistsError):
        _run(run_cfg, services=services)
    assert marker.read_text() == "existing run"


def _bound_deployment(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch, services: GenSimServices
) -> tuple[dict, dict]:
    """Run planning and binding with a stubbed execution receipt."""
    from embodichain.gen_sim.scene_engine.pipeline import generate
    from embodichain.gen_sim import _run_execution

    monkeypatch.setattr(
        generate,
        "generate_scene_from_image",
        lambda image, output, **kwargs: _write_scene(output),
    )
    monkeypatch.setattr(
        _run_execution,
        "_execute_deployment",
        lambda path, **kwargs: {
            "status": "succeeded",
            "completed": True,
            "all_success": True,
            "effect_assurance": "verified",
        },
    )
    with services:
        _run(run_cfg, services=services)
    root = run_cfg.output / "deployment"
    return (
        json.loads((root / "program.json").read_text()),
        yaml.safe_load((root / "integration.yaml").read_text()),
    )


def _node(node_id: str, call: dict, depends_on: list[str], **semantic) -> dict:
    return dict(
        id=node_id,
        step_id="step_01",
        call=call,
        depends_on=depends_on,
        semantic=dict(object="source", **semantic),
    )


@pytest.mark.parametrize("configured", [False, True])
@pytest.mark.parametrize("clearance", [0.0, 0.02])
def test_relative_placement_validators_follow_the_selected_lowerer(
    run_cfg: _RunCfg,
    monkeypatch: pytest.MonkeyPatch,
    configured: bool,
    clearance: float,
) -> None:
    instruction = "Put the cube right of the table"
    semantic = dict(
        reference="table", relation="right_of", intent={"relation": "right_of"}
    )
    place = dict(
        kind="registered",
        call_id="simulation.place_relative",
        arguments={"object": "source", "reference": "table", "relation": "right_of"},
        resources={},
    )
    plan = {
        "nodes": [
            _node(
                "pick_cube",
                dict(kind="pick", object="source", resources={}),
                [],
                **semantic,
            ),
            _node("place_cube", place, ["pick_cube"], **semantic),
        ],
        "requirements": [
            dict(id="r1", quote=instruction, node_ids=["pick_cube", "place_cube"])
        ],
    }
    route = {
        "object_id": "source",
        "reference_entity_id": "table",
        "relation": "right_of",
        "world_displacement": [0.0, 0.30, 0.005],
    }
    services = (
        {
            "registered_semantic_lowerers": [
                {"kind": "place_relative", "routes": [route]}
            ]
        }
        if configured
        else {}
    )
    run_cfg = _RunCfg(
        **{
            **run_cfg.to_dict(),
            "instruction": instruction,
            "binding": {"runtime_services": services, "release_clearance": clearance},
        }
    )

    program, integration = _bound_deployment(
        run_cfg,
        monkeypatch,
        _services(step=_step(relation="right_of"), plan=plan),
    )

    validators = program["program"]["items"][1]["validators"]
    (lowerer,) = integration["runtime_services"]["registered_semantic_lowerers"]
    if configured:
        # The configured route owns its target; no measured validator contradicts it.
        assert lowerer["routes"] == [route]
        assert validators == []
    else:
        (validator,) = validators
        # The route is the release pose; acceptance still measures the resting
        # landing pose. Explicit zero clearance retains contact placement.
        landing = validator["displacement"]
        release = lowerer["routes"][0]["world_displacement"]
        assert release[:2] == landing[:2]
        assert landing[2] == pytest.approx(0.005)
        assert release[2] == pytest.approx(0.005 + clearance)


@pytest.mark.parametrize("lift_height_m", [None, 0.10])
def test_held_without_reference_validates_its_terminal_pose(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch, lift_height_m: float | None
) -> None:
    intent = {"orientation_goal": "upright", "terminal_behavior": "hold"}
    instruction = "Hold the cube upright"
    if lift_height_m is not None:
        instruction = (
            "Lift the cube vertically by more than 10 centimetres and keep it held"
        )
        intent = {
            "direction": "up",
            "lift_height_m": lift_height_m,
            "terminal_behavior": "hold",
        }
    semantic = dict(
        reference=None,
        relation="none",
        intent=intent,
    )
    hold = dict(
        kind="registered",
        call_id="simulation.move_held_object",
        arguments={"target": "hold_pose"},
        resources={},
    )
    plan = {
        "nodes": [
            _node(
                "pick_cube",
                dict(kind="pick", object="source", resources={}),
                [],
                **semantic,
            ),
            _node("hold_cube", hold, ["pick_cube"], **semantic),
        ],
        "requirements": [
            dict(id="r1", quote=instruction, node_ids=["pick_cube", "hold_cube"])
        ],
    }
    grounding = {
        "objects": [
            dict(
                id="source",
                description="red cube",
                bbox=[100, 200, 300, 500],
                provenance="observed",
            )
        ],
        "bindings": {"step_01.object": ["source"]},
    }
    step = _step(
        task_type="E2" if lift_height_m is None else "E1",
        target=_selector(),
        relation="none",
        **intent,
    )
    run_cfg = _RunCfg(**{**run_cfg.to_dict(), "instruction": instruction})

    program, integration = _bound_deployment(
        run_cfg, monkeypatch, _services(step=step, grounding=grounding, plan=plan)
    )

    # A lift validator would measure from the transport start, after Pick has
    # already lifted the object; the held pose itself is the terminal goal.
    near, *other = program["program"]["items"][1]["validators"]
    assert near["kind"] == "object_near_target"
    assert [item["kind"] for item in other] == (
        ["object_upright"] if lift_height_m is None else []
    )
    (lowerer,) = integration["runtime_services"]["registered_semantic_lowerers"]
    pose = lowerer["routes"][0]["pose"]
    assert program["targets"][near["target"]] == {
        "kind": "pose",
        "position": pose["position"],
        "quaternion_xyzw": pose["quaternion_xyzw"],
    }
    if lift_height_m is not None:
        # Match the initial object origin of the synthetic scene.
        x, y, z = pose["position"]
        assert [x, y] == pytest.approx([0.40, -0.12])
        assert z - near["position_tolerance"] > 0.34 + lift_height_m


def test_run_config_rejects_output_inside_the_reused_task(run_cfg: _RunCfg) -> None:
    task = run_cfg.image.parent / "plan"
    task.mkdir()
    (task / "task_plan_manifest.json").write_text("{}")
    source = run_cfg.image.parent / "job.yaml"
    source.write_text(
        yaml.safe_dump(
            {
                "schema_version": "embodichain.gensim-run/v1",
                "image": "input.png",
                "runtime": "runtime.yaml",
                "execution_policy": "policy.yaml",
                "instruction": run_cfg.instruction,
                "task": "plan",
                "output": "plan/new-run",
            }
        )
    )
    with pytest.raises(ValueError, match="source task must not overlap"):
        _load_run_config(argparse.Namespace(config=source))


@pytest.mark.parametrize("changed", ["instruction", "image"])
def test_reused_task_must_plan_the_run_instruction_and_image(
    run_cfg: _RunCfg, changed: str
) -> None:
    from embodichain.gen_sim.workflow import plan_image_task

    with _services() as services:
        task = plan_image_task(
            run_cfg.image,
            run_cfg.instruction,
            run_cfg.image.parent / "plan",
            task_id=run_cfg.task_id,
            services=services,
        )
    image = run_cfg.image.parent / "other.png"
    Image.new("RGB", (100, 80), "black").save(image)
    change = (
        {"instruction": "Put the cube inside the box"}
        if changed == "instruction"
        else {"image": image}
    )
    cfg = _RunCfg(**{**run_cfg.to_dict(), "task": task, **change})
    with pytest.raises(ValueError, match="different instruction or image"):
        _run(cfg)
    assert not cfg.output.exists()


def test_workflow_hands_verified_hybrid_scene_objects_to_generation(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch
) -> None:
    from embodichain.gen_sim import _run_binding, scene_providers
    from embodichain.gen_sim.task_engine.hybrid import publish_hybrid
    from embodichain.gen_sim.workflow import load_task_plan

    roles = ("cube_native", "table")
    ground = run_cfg.image.parent / "ground.json"
    ground.write_text(
        json.dumps(
            {
                "image_sha256": hashlib.sha256(run_cfg.image.read_bytes()).hexdigest(),
                "grounding": {
                    "bindings": {uid: [uid] for uid in roles},
                    "objects": [
                        dict(
                            id=uid,
                            description=uid,
                            bbox=[100, 100, 200, 200],
                            provenance="observed",
                        )
                        for uid in roles
                    ],
                },
            }
        )
    )
    operation = dict(
        template="E1",
        object="cube_native",
        reference="table",
        relation="on",
        quote=run_cfg.instruction,
    )
    plan_root = run_cfg.image.parent / "hybrid-plan"
    with GenSimServices(
        GenSimServicesCfg(),
        injected={
            "task_image_grounding": _ScriptedChat({"operations": [operation]}),
            "task_interpretation": _ScriptedChat(
                {"issues": [], "source_operations": [operation]}
            ),
        },
    ) as services:
        publish_hybrid(
            run_cfg.instruction,
            run_cfg.task_id,
            run_cfg.image,
            plan_root,
            services,
            scene_grounding=ground,
        )
    plan = load_task_plan(plan_root)
    requests = []

    def submit(request, *, idempotency_key):
        requests.append(request)
        raise RuntimeError("stop before generation")

    monkeypatch.setattr(
        scene_providers,
        "load_scene_generation_provider",
        lambda *args: SimpleNamespace(submit=submit),
    )
    monkeypatch.setattr(_run_binding, "_load_runtime", lambda cfg: (None, None, None))
    with GenSimServices(GenSimServicesCfg()) as services:
        with pytest.raises(RuntimeError, match="stop before generation"):
            _run(
                run_cfg.replace(
                    task=plan_root,
                    scene_provider={
                        "id": "probe",
                        "profile": {},
                        "options": {"seed": 42},
                    },
                ),
                services=services,
            )
    (request,) = requests
    assert request.options == {"seed": 42}
    assert request.task_spec_path == run_cfg.output / "task" / "task_spec_v1.json"
    assert request.task_spec_sha256 == plan["artifacts"]["task_spec_v1.json"]
    assert (
        request.task_spec_sha256
        == hashlib.sha256(request.task_spec_path.read_bytes()).hexdigest()
    )


@pytest.mark.parametrize("corrupted_artifact", [None, "input.png", "robot-mask.png"])
def test_workflow_reuses_the_grounded_cleaned_image(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch, corrupted_artifact: str | None
) -> None:
    from embodichain.gen_sim import _robot_cleanup, _run_execution, workflow
    from embodichain.gen_sim.scene_engine.pipeline import generate

    Image.new("RGB", (640, 480), "white").save(run_cfg.image)
    run_cfg.input_camera = {
        "view": "robodojo_dual_arm_head",
        "sha256": hashlib.sha256(run_cfg.image.read_bytes()).hexdigest(),
    }
    scene_inputs = []

    def cleanup(source: Path, output: Path, **kwargs: object) -> None:
        output.mkdir()
        with Image.open(source) as original:
            original.save(output / "original.png")
            cleaned = original.copy()
        cleaned.putpixel((320, 479), (0, 0, 0))
        cleaned.save(output / "input.png")
        cleaned.save(output / "editor-response.png")
        mask = Image.new("L", cleaned.size)
        mask.putpixel((320, 479), 255)
        for name in ("robot", "arms", "grippers", "camera-support"):
            mask.save(output / f"{name}-mask.png")
        (output / "preparation.json").write_text(
            json.dumps(
                {
                    "outside_mask_pixels_checked": 640 * 480 - 1,
                    "outside_mask_pixels_changed": 0,
                    "inside_mask_pixels_changed": 1,
                }
            )
        )

    def generate_scene(image, output, **kwargs):
        scene_inputs.append(hashlib.sha256(Path(image).read_bytes()).hexdigest())
        _write_scene(output)

    monkeypatch.setattr(_robot_cleanup, "clean_robot_image", cleanup)
    monkeypatch.setattr(generate, "generate_scene_from_image", generate_scene)
    monkeypatch.setattr(
        _run_execution,
        "_execute_deployment",
        lambda *args, **kwargs: {
            "status": "succeeded",
            "completed": True,
            "all_success": True,
        },
    )
    with _services() as services:
        first = _run(run_cfg, services=services)
    assert first["stages"]["image_preprocessing"] == "succeeded"
    assert first["source_image_sha256"] != first["image_sha256"]
    assert scene_inputs == [first["image_sha256"]]
    task = run_cfg.output / "task"
    assert workflow.load_task_plan(task)["image_sha256"] == first["image_sha256"]

    if corrupted_artifact:
        # Corrupting only the mask preserves the plan image hash but breaks the audit.
        Image.new("L", (640, 480)).save(
            run_cfg.output / "image_preprocessing" / corrupted_artifact
        )
    reused = run_cfg.replace(task=task, output=run_cfg.output.parent / "reuse")

    def unexpected_call(*args, **kwargs):
        pytest.fail("Reusing a grounded Task Plan must not clean or plan again")

    monkeypatch.setattr(_robot_cleanup, "clean_robot_image", unexpected_call)
    monkeypatch.setattr(workflow, "plan_image_task", unexpected_call)
    with GenSimServices(
        GenSimServicesCfg(),
        injected={
            "task_image_grounding": _ScriptedChat(
                {
                    "objects": {"source": "cube_native", "table": "table"},
                    "resources": {"default_primary": "primary_manipulator"},
                }
            ),
        },
    ) as services:
        if corrupted_artifact:
            with pytest.raises(ValueError, match="image hash|pixel audit"):
                _run(reused, services=services)
            assert scene_inputs == [first["image_sha256"]]
            return
        second = _run(reused, services=services)
    assert second["stages"]["image_preprocessing"] == "reused"
    assert second["stages"]["task_plan"] == "reused"
    assert second["plan_digest"] == first["plan_digest"]
    assert scene_inputs == [first["image_sha256"]] * 2


def test_declared_camera_cannot_be_used_with_a_different_frame(
    run_cfg: _RunCfg,
) -> None:
    Image.new("RGB", (640, 480), "white").save(run_cfg.image)
    cfg = run_cfg.replace(
        input_camera={"view": "robodojo_dual_arm_head", "sha256": "0" * 64}
    )
    with pytest.raises(ValueError, match="exact 640"):
        _run(cfg)
    assert not cfg.output.exists()


def test_run_config_rejects_cleanup_for_a_wrist_view(run_cfg: _RunCfg) -> None:
    with pytest.raises(ValueError, match="robodojo_dual_arm_head"):
        run_cfg.replace(
            input_camera={
                "view": "robodojo_wrist",
                "sha256": hashlib.sha256(run_cfg.image.read_bytes()).hexdigest(),
            }
        )


def test_runtime_mesh_handoff_bakes_axis_and_scale_without_changing_source(
    tmp_path: Path,
) -> None:
    from embodichain.gen_sim._run_binding import _physical_scene

    scene = tmp_path / "scene"
    _write_scene(scene)
    export = scene / "scene_export"
    source = export / "table.glb"
    before = source.read_bytes()
    data = json.loads((export / "scene_config.json").read_text())
    data["background"][0]["body_scale"] = [2.0, 3.0, 4.0]
    authored = {
        "approximation": "convex_decomposition",
        "max_hulls": 8,
        "acd_method": "vhacd",
    }
    data["background"][0]["shape"]["collision"] = authored
    result = _physical_scene(export, data, tmp_path / "runtime-assets")
    table = result["background"][0]
    # An authored collision policy is kept; other meshes follow their hull budget.
    assert table["shape"]["collision"] == authored
    cube = result["rigid_object"][0]["shape"]["collision"]
    assert cube["approximation"] == "convex_hull"
    mesh = trimesh.load_scene(table["shape"]["fpath"])
    vertices = np.concatenate(
        [geometry.vertices for geometry in mesh.geometry.values()]
    )
    # Y-up scale is applied first; source Y thickness becomes native Z thickness.
    # Native coordinates themselves must be Z-up: a scene-node rotation is
    # insufficient when native graphics and collision loaders differ.
    assert np.ptp(vertices, axis=0) == pytest.approx([1.2, 2.4, 0.12], abs=1e-6)
    assert table["body_scale"] == [1.0, 1.0, 1.0]
    assert source.read_bytes() == before


def test_runtime_handoff_keeps_the_exported_orientation_of_a_lying_object(
    tmp_path: Path,
) -> None:
    from copy import deepcopy

    from scipy.spatial.transform import Rotation

    from embodichain.gen_sim._run_binding import _physical_scene
    from embodichain.lab.sim.cfg import RigidObjectCfg

    scene = tmp_path / "scene"
    _write_scene(scene)
    export = scene / "scene_export"
    data = json.loads((export / "scene_config.json").read_text())
    # A mug lying on its side, with angles as an export writes them: intrinsic
    # X-Y-Z degrees. Read in the extrinsic order, it would turn 65 degrees.
    entry = data["rigid_object"][0]
    entry["init_rot"] = [90.7, -46.3, -0.8]

    result = _physical_scene(export, data, tmp_path / "runtime-assets")

    # Loaded as a deployment loads it, the mug keeps its exported pose.
    (item,) = result["rigid_object"]
    pose = np.asarray(RigidObjectCfg.from_dict(deepcopy(item)).init_local_pose)
    exported = Rotation.from_euler("XYZ", entry["init_rot"], degrees=True)
    assert pose[:3, :3] == pytest.approx(exported.as_matrix(), abs=1e-9)
    assert pose[:3, 3] == pytest.approx(entry["init_pos"])


@pytest.mark.parametrize(
    ("relation", "expected"),
    [
        ("right_of", [0.0, 0.12, 0.005]),
        ("left_of", [0.0, -0.12, 0.005]),
        ("front_of", [-0.12, 0.0, 0.005]),
        ("on", [0.0, 0.0, 0.105]),
    ],
)
def test_relative_placement_offsets_follow_shared_world_axes(
    tmp_path: Path, relation: str, expected: list[float]
) -> None:
    from embodichain.gen_sim._run_binding import _relative_displacement

    # 0.1 m cubes; the side gap is 0.02 m and the release clearance 0.005 m.
    trimesh.creation.box(extents=[0.1, 0.1, 0.1]).export(tmp_path / "cube.glb")
    entry = {"shape": {"fpath": "cube.glb"}, "init_rot": [0, 0, 0]}
    displacement = _relative_displacement(entry, entry, relation, tmp_path)
    assert displacement == pytest.approx(expected, abs=1e-6)


def test_directional_relations_follow_the_source_camera_view(
    tmp_path: Path,
) -> None:
    from embodichain.gen_sim._run_binding import (
        _relation_axes,
        _relative_displacement,
    )

    # The RoboTwin head camera looks along +y with its left along -x, so an
    # instruction's "right of" is world +x and "in front of" is world -y.
    camera = {"left": [-1.0, 0.0, 0.0], "forward": [0.0, 0.6, -0.8]}
    axes = _relation_axes({"camera": camera})
    trimesh.creation.box(extents=[0.1, 0.1, 0.1]).export(tmp_path / "cube.glb")
    entry = {"shape": {"fpath": "cube.glb"}, "init_rot": [0, 0, 0]}

    right = _relative_displacement(entry, entry, "right_of", tmp_path, axes=axes)
    front = _relative_displacement(entry, entry, "front_of", tmp_path, axes=axes)
    assert right == pytest.approx([0.12, 0.0, 0.005], abs=1e-6)
    assert front == pytest.approx([0.0, -0.12, 0.005], abs=1e-6)


def _export_z_up(mesh: trimesh.Trimesh, path: Path) -> None:
    """Write a body-frame Z-up mesh as the Y-up GLB a scene export holds."""
    from embodichain.gen_sim.scene_engine.randomization._geometry import (
        _Y_UP_TO_Z_UP,
    )

    mesh = mesh.copy()
    mesh.vertices = np.asarray(mesh.vertices) @ _Y_UP_TO_Z_UP
    mesh.export(path)


def test_axis_alignment_frame_points_local_z_at_the_narrow_end(
    tmp_path: Path,
) -> None:
    from scipy.spatial.transform import Rotation

    from embodichain.gen_sim._run_binding import _align_body_frame, _z_up_mesh

    # A bottle lying along body x with its narrow neck toward -x.
    body = trimesh.creation.cylinder(radius=0.04, height=0.2)
    neck = trimesh.creation.cylinder(radius=0.012, height=0.06)
    neck.apply_translation([0.0, 0.0, 0.13])
    bottle = trimesh.util.concatenate([body, neck])
    bottle.apply_transform(
        trimesh.transformations.rotation_matrix(-np.pi / 2, [0, 1, 0])
    )
    _export_z_up(bottle, tmp_path / "bottle.glb")
    entry = {
        "shape": {"shape_type": "Mesh", "fpath": "bottle.glb"},
        "init_rot": [0.0, 0.0, 30.0],
    }
    # Simulation reads init_rot as intrinsic X-Y-Z; the aligned frame's pitch
    # is near 90 degrees, where an extrinsic reading would differ.

    def world(value: dict) -> np.ndarray:
        rotation = Rotation.from_euler("XYZ", value["init_rot"], degrees=True)
        return rotation.apply(np.asarray(_z_up_mesh(value, tmp_path).vertices))

    before = world(entry)
    _align_body_frame(entry, tmp_path)

    rotation = Rotation.from_euler("XYZ", entry["init_rot"], degrees=True)
    neck_direction = Rotation.from_euler("z", 30, degrees=True).apply([-1, 0, 0])
    assert rotation.apply([0, 0, 1]) == pytest.approx(neck_direction, abs=0.02)
    assert world(entry) == pytest.approx(before, abs=1e-6)

    # Baked into the run's native mesh and loaded as a deployment loads it,
    # the realigned bottle still occupies the same place.
    from copy import deepcopy

    from embodichain.gen_sim._run_binding import _physical_scene
    from embodichain.lab.sim.cfg import RigidObjectCfg

    entry.update(uid="bottle", init_pos=[0.0, 0.0, 0.0], body_type="dynamic")
    data = {
        "format": "embodichain.scene-export/v1",
        "background": [],
        "rigid_object": [entry],
        "articulation": [],
    }
    (item,) = _physical_scene(tmp_path, data, tmp_path / "runtime")["rigid_object"]
    pose = np.asarray(RigidObjectCfg.from_dict(deepcopy(item)).init_local_pose)
    native = trimesh.load_scene(item["shape"]["fpath"])
    vertices = np.concatenate([part.vertices for part in native.geometry.values()])
    loaded = vertices @ pose[:3, :3].T + pose[:3, 3]
    assert loaded.min(axis=0) == pytest.approx(before.min(axis=0), abs=1e-4)
    assert loaded.max(axis=0) == pytest.approx(before.max(axis=0), abs=1e-4)


@pytest.mark.parametrize(("relation", "gap"), [("on", 0.002), ("above", 0.05)])
def test_held_tool_target_puts_its_wide_end_on_the_reference(
    tmp_path: Path, relation: str, gap: float
) -> None:
    from embodichain.gen_sim._run_binding import _held_contact_pose

    # A hammer along body x: a thin handle and a wide head at +x.
    handle = trimesh.creation.box(extents=[0.2, 0.02, 0.02])
    head = trimesh.creation.box(extents=[0.03, 0.03, 0.1])
    head.apply_translation([0.1, 0.0, 0.04])
    _export_z_up(trimesh.util.concatenate([handle, head]), tmp_path / "hammer.glb")
    trimesh.creation.box(extents=[0.04, 0.04, 0.04]).export(tmp_path / "cube.glb")
    # The hammer lies yawed by 90 degrees, its head toward world +y.
    hammer = {
        "uid": "tool_001",
        "shape": {"fpath": "hammer.glb"},
        "init_pos": [0.0, 0.0, 0.81],
        "init_rot": [0.0, 0.0, 90.0],
    }
    block = {
        "uid": "cube_001",
        "shape": {"fpath": "cube.glb"},
        "init_pos": [0.2, 0.1, 0.76],
        "init_rot": [0.0, 0.0, 30.0],
    }

    pose, displacement = _held_contact_pose(hammer, block, relation, tmp_path)

    assert (pose["kind"], pose["entity_id"]) == ("scene_entity", "cube_001")
    # The head (centered 0.1 along the handle, bottom z -0.01) sits on the block top.
    assert displacement == pytest.approx([0.0, -0.1, 0.03 + gap], abs=3e-3)
    # The runtime replaces the block rotation with world_orientation and then
    # applies relative_pose; the result is the hammer's initial orientation at
    # the displaced position.
    resolved = np.eye(4)
    resolved[:3, :3] = np.reshape(pose["world_orientation"], (3, 3))
    resolved[:3, 3] = block["init_pos"]
    resolved = resolved @ np.reshape(pose["relative_pose"], (4, 4))
    yaw = trimesh.transformations.rotation_matrix(np.pi / 2, [0, 0, 1])[:3, :3]
    assert resolved[:3, :3] == pytest.approx(yaw, abs=1e-6)
    assert resolved[:3, 3] == pytest.approx(
        np.asarray(block["init_pos"]) + displacement, abs=1e-6
    )


def test_upright_hold_turns_the_grasped_side_toward_the_holding_arm(
    tmp_path: Path,
) -> None:
    from scipy.spatial.transform import Rotation

    from embodichain.gen_sim._run_binding import _align_body_frame, _held_contact_pose

    # A bottle lying along world x, its neck toward -x, picked from above by
    # an arm anchored in front-left of it.
    body = trimesh.creation.cylinder(radius=0.04, height=0.2)
    neck = trimesh.creation.cylinder(radius=0.012, height=0.06)
    neck.apply_translation([0.0, 0.0, 0.13])
    bottle = trimesh.util.concatenate([body, neck])
    bottle.apply_transform(
        trimesh.transformations.rotation_matrix(-np.pi / 2, [0, 1, 0])
    )
    _export_z_up(bottle, tmp_path / "bottle.glb")
    entry = {
        "uid": "bottle_001",
        "shape": {"fpath": "bottle.glb"},
        "init_pos": [0.0, 0.0, 0.78],
        "init_rot": [0.0, 0.0, 0.0],
    }
    _align_body_frame(entry, tmp_path)
    anchor = [0.0, -0.4]

    pose, displacement = _held_contact_pose(
        entry, None, None, tmp_path, upright=True, toward=anchor
    )

    rotation = Rotation.from_quat(pose["quaternion_xyzw"])
    initial = Rotation.from_euler("XYZ", entry["init_rot"], degrees=True)
    assert rotation.apply([0, 0, 1]) == pytest.approx([0, 0, 1], abs=1e-6)
    # The side that faced up, where a top grasp holds it, now faces the arm.
    grasped_side = rotation.apply(initial.inv().apply([0, 0, 1]))
    # The length axis is estimated from surface samples.
    assert grasped_side == pytest.approx([0, -1, 0], abs=0.01)
    # Held 10 cm above its initial footprint: the 0.04 m-radius body rested
    # with its bottom at z 0.74, so the upright base, 0.1 m below the body
    # center origin, is at 0.84.
    assert pose["position"][2] - 0.1 == pytest.approx(0.84, abs=0.005)
    assert displacement[2] == pytest.approx(pose["position"][2] - 0.78)

    # Holding it above the table it rests on lifts it in place rather than
    # carrying it to the table center.
    trimesh.creation.box(extents=[1.2, 0.05, 0.7]).export(tmp_path / "table.glb")
    table = {"uid": "table", "shape": {"fpath": "table.glb"}}
    table["init_pos"] = [0.4, 0.2, 0.715]
    pose, _ = _held_contact_pose(
        entry, table, "above", tmp_path, upright=True, toward=anchor
    )
    resolved = (
        np.asarray(table["init_pos"])
        + np.reshape(pose["world_orientation"], (3, 3))
        @ np.reshape(pose["relative_pose"], (4, 4))[:3, 3]
    )
    assert resolved[:2] == pytest.approx([0.0, 0.0], abs=0.01)
    assert resolved[2] - 0.1 == pytest.approx(0.74 + 0.05, abs=0.005)


def test_support_landing_prefers_the_robot_side_when_arms_are_anchored(
    tmp_path: Path,
) -> None:
    from embodichain.gen_sim._run_binding import _placement

    # Y-up exports: a 1.2 x 0.7 m tabletop 5 cm thick, and a 5 cm cube.
    trimesh.creation.box(extents=[1.2, 0.05, 0.7]).export(tmp_path / "table.glb")
    trimesh.creation.box(extents=[0.05, 0.05, 0.05]).export(tmp_path / "cube.glb")
    table = {"shape": {"fpath": "table.glb"}, "init_pos": [0.0, 0.0, 0.715]}
    cube = {"shape": {"fpath": "cube.glb"}, "init_pos": [0.2, 0.1, 0.765]}

    _, centered = _placement(cube, table, tmp_path, [])
    _, front = _placement(cube, table, tmp_path, [], robot_xy=[0.0, -0.42])

    assert centered[:2] == pytest.approx([0.0, 0.0], abs=1e-6)
    # The landing is inset 15 cm from the robot-side rim at y = -0.35.
    assert front[:2] == pytest.approx([0.0, -0.2], abs=1e-6)


def test_resource_anchors_select_the_nearest_arm(run_cfg: _RunCfg) -> None:
    from embodichain.gen_sim._run_binding import _nearest_resource

    anchors = {"left": [-0.3, -0.42], "right": [0.3, -0.42]}
    assert _nearest_resource(anchors, [-0.17, -0.07, 0.74]) == "left"
    assert _nearest_resource(anchors, [0.15, 0.0, 0.74]) == "right"
    with pytest.raises(ValueError, match="resource_anchors"):
        _RunCfg(**{**run_cfg.to_dict(), "binding": {"resource_anchors": {"left": [0]}}})
    with pytest.raises(ValueError, match="release_clearance"):
        _RunCfg(**{**run_cfg.to_dict(), "binding": {"release_clearance": -0.01}})
    with pytest.raises(ValueError, match="handover_pose"):
        _RunCfg(**{**run_cfg.to_dict(), "binding": {"handover_pose": "table_center"}})
    with pytest.raises(ValueError, match="accept_settled_hold"):
        _RunCfg(**{**run_cfg.to_dict(), "binding": {"accept_settled_hold": 1}})


def test_registered_calls_get_templates_keyed_by_call_id() -> None:
    from embodichain.gen_sim._run_binding import _register_call_options

    options = {"place": {"kind": "place", "hand_interp_steps": 12}}
    monitors: dict = {}
    call = {"kind": "registered", "call_id": "simulation.place_relative"}
    _register_call_options(
        options, monitors, call, "simulation.place_relative", "place", "place"
    )
    _register_call_options(
        options,
        monitors,
        {"kind": "pick"},
        "pick",
        "pick",
        "pick_up",
        accept_settled_hold=True,
    )

    assert options["simulation.place_relative"] == options["place"]
    assert options["simulation.place_relative"] is not options["place"]
    assert options["pick"] == {"kind": "pick_up"}
    assert set(monitors) == {"place", "simulation.place_relative", "pick"}
    assert "params" not in monitors["place"]
    assert set(monitors["pick"]["params"]) == {
        "settled_linear_velocity_threshold",
        "settled_angular_velocity_threshold",
    }


def test_configured_lowerers_take_precedence_over_automatic_ones() -> None:
    from embodichain.gen_sim._run_binding import _with_automatic_lowerers

    route = {"object_id": "a", "reference_entity_id": "b", "relation": "on"}
    configured = {"registered_semantic_lowerers": [{"kind": "place_relative"}]}
    services = _with_automatic_lowerers(configured, [route], ["a", "a"])
    assert services["registered_semantic_lowerers"] == [
        {"kind": "place_relative"},
        {"kind": "axis_align", "object_ids": ["a"]},
    ]
    assert configured == {"registered_semantic_lowerers": [{"kind": "place_relative"}]}
    assert _with_automatic_lowerers({}, [], []) == {}
    held = {"object_id": "a", "target_id": "t", "pose": {"kind": "scene_entity"}}
    assert _with_automatic_lowerers({}, [], [], [held]) == {
        "registered_semantic_lowerers": [{"kind": "move_held_object", "routes": [held]}]
    }


def test_room_adds_visual_shell_and_authored_floor_collider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import embodichain.data
    from embodichain.gen_sim._run_binding import _room_entries

    bundle = tmp_path / "WoodLab" / "wood_lab"
    (bundle / "collision").mkdir(parents=True)
    (bundle / "visual").mkdir()
    (bundle / "wood_lab.usda").write_text("#usda 1.0\n")
    (bundle / "collision" / "floor.usda").write_text(
        "double3 xformOp:translate = (0.7, 0, -0.03)\n"
        "double3 xformOp:scale = (5.6, 5.2, 0.06)\n"
    )
    # A Y-up room shell: 2 m tall, its floor at height 0.
    shell = trimesh.creation.box(extents=[4.0, 2.0, 3.0])
    shell.apply_translation([0.0, 1.0, 0.0])
    shell.export(bundle / "visual" / "room.glb")
    monkeypatch.setattr(
        embodichain.data, "get_data_path", lambda path: str(tmp_path / path)
    )

    room = _room_entries("WoodLab", tmp_path / "assets")

    assert room["floor"]["shape"] == {"shape_type": "Cube", "size": [5.6, 5.2, 0.06]}
    assert room["floor"]["init_pos"] == [0.7, 0.0, -0.03]
    assert room["floor"]["body_type"] == "static"
    mesh = trimesh.load(room["visual"]["shape"]["fpath"], force="mesh")
    assert mesh.bounds[0] == pytest.approx([-2.0, -1.5, 0.0], abs=1e-6)
    assert mesh.bounds[1] == pytest.approx([2.0, 1.5, 2.0], abs=1e-6)


def test_run_config_rejects_invalid_room_and_recording(run_cfg: _RunCfg) -> None:
    with pytest.raises(ValueError, match="room must name"):
        _RunCfg(**{**run_cfg.to_dict(), "room": "wood lab"})
    with pytest.raises(TypeError, match="recording must be a boolean"):
        _RunCfg(**{**run_cfg.to_dict(), "recording": "yes"})
    # A release height is judged around the container: it must be an obstacle.
    with pytest.raises(ValueError, match="requires used_object_obstacles"):
        _RunCfg(
            **{
                **run_cfg.to_dict(),
                "binding": {"collision_world": True, "lowest_reachable_release": True},
            }
        )


def test_episode_recording_keeps_every_camera_frame_and_state(tmp_path: Path) -> None:
    import torch
    from embodichain.gen_sim._run_execution import _EpisodeRecording

    pose = Mock()
    pose.get_local_pose.return_value = torch.eye(4).unsqueeze(0)
    sim = Mock()
    sim.get_rigid_object_uid_list.return_value = ["cube"]
    sim.get_rigid_object.return_value = pose
    sim.get_articulation_uid_list.return_value = ["bell"]
    sim.get_articulation.return_value = SimpleNamespace(
        joint_names=["button"], get_qpos=lambda: torch.tensor([[-0.002]])
    )
    recording = _EpisodeRecording(SimpleNamespace(step_dt=0.04, sim=sim), tmp_path)
    for value in (0, 255):
        recording.observe(
            {
                "sensor": {
                    "cam_head": {
                        "color": torch.full((1, 16, 16, 4), value, dtype=torch.uint8)
                    }
                },
                "robot": {"qpos": torch.zeros(1, 2)},
            }
        )

    manifest = recording.write({"completed": False})

    assert manifest["fps"] == pytest.approx(25.0)
    assert manifest["cameras"]["cam_head"] == {"frames": 2, "width": 16, "height": 16}
    assert (tmp_path / "cam_head.mp4").is_file()
    states = [
        json.loads(line)
        for line in (tmp_path / "states.jsonl").read_text().splitlines()
    ]
    assert [state["control_step"] for state in states] == [0, 1]
    assert states[1]["objects"] == {"cube": [0.0, 0.0, 0.0]}
    assert states[1]["articulations"] == {"bell": {"button": pytest.approx(-0.002)}}


def test_runtime_mesh_sidecars_preserve_each_assets_texture(tmp_path: Path) -> None:
    from embodichain.gen_sim._run_binding import _physical_scene

    scene = tmp_path / "scene"
    _write_scene(scene)
    export = scene / "scene_export"
    colors = {"table": (255, 0, 0), "cube_native": (0, 0, 255)}
    for uid, color in colors.items():
        box = trimesh.creation.box([0.1, 0.1, 0.1])
        box.visual = trimesh.visual.texture.TextureVisuals(
            uv=np.zeros((len(box.vertices), 2)),
            material=trimesh.visual.material.SimpleMaterial(
                image=Image.new("RGB", (2, 2), color), name="shared_material_name"
            ),
        )
        box.export(export / (uid + ".glb"))
    data = json.loads((export / "scene_config.json").read_text())
    result = _physical_scene(export, data, tmp_path / "native")
    for entry in result["background"] + result["rigid_object"]:
        native = trimesh.load_scene(entry["shape"]["fpath"])
        geometry = next(iter(native.geometry.values()))
        assert (
            geometry.visual.material.image.convert("RGB").getpixel((0, 0))
            == colors[entry["uid"]]
        )


@pytest.mark.parametrize("outcome", ["success", "failure", "exception"])
def test_execution_commits_only_success_and_always_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    from embodichain.gen_sim._run_execution import _execute_deployment
    from embodichain.lab.gym.envs import demo
    from embodichain.lab.gym.utils import gym_utils, registration
    from embodichain.lab.sim import SimulationManager

    path = tmp_path / "task.yaml"
    path.write_text("id: execution-test\n")
    env = Mock()
    native_cfg = SimpleNamespace(
        sim_cfg=SimpleNamespace(device="cuda:0", headless=False)
    )
    monkeypatch.setattr(gym_utils, "config_to_cfg", lambda *args, **kwargs: native_cfg)
    monkeypatch.setattr(registration, "discover_task_packages", lambda: None)
    monkeypatch.setattr(registration, "execute_init_hooks", lambda: None)
    monkeypatch.setattr(
        registration,
        "get_env_spec",
        lambda _: SimpleNamespace(make=lambda **kwargs: env),
    )
    cleanup = Mock()
    monkeypatch.setattr(SimulationManager, "flush_cleanup_queue", cleanup)
    result = SimpleNamespace(
        completed=outcome == "success",
        all_success=outcome == "success",
        to_metadata=lambda: {},
    )
    execute = Mock(
        return_value=result,
        side_effect=(
            RuntimeError("execution failed") if outcome == "exception" else None
        ),
    )
    monkeypatch.setattr(demo, "execute_demo_episode", execute)
    if outcome == "exception":
        with pytest.raises(RuntimeError, match="execution failed"):
            _execute_deployment(path, device=None, headless=True)
        assert env.reset.call_count == 1
    else:
        report = _execute_deployment(path, device=None, headless=True)
        assert report["all_success"] is (outcome == "success")
        assert env.reset.call_args.kwargs == {
            "options": {"save_data": outcome == "success"}
        }
    assert env.reset.call_args_list[0].kwargs == {"options": {"save_data": False}}
    assert native_cfg.sim_cfg.device == "cuda:0"
    env.close.assert_called_once_with(exit_process=False)
    cleanup.assert_called_once_with()


def test_run_cli_propagates_native_failure_as_nonzero_exit(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch
) -> None:
    from embodichain.cli.main import main
    from embodichain.gen_sim import _run_config, _workflow

    monkeypatch.setattr(_run_config, "_load_run_config", lambda args: run_cfg)
    monkeypatch.setattr(_workflow, "_run", lambda cfg: {"status": "failed"})
    with pytest.raises(SystemExit) as error:
        main(["gensim", "run", "--config", "run.yaml"])
    assert error.value.code == 1


@pytest.mark.parametrize("seen", [True, False])
def test_grounded_hybrid_placement_uses_scene_qualification(run_cfg, seen):
    from embodichain.gen_sim.workflow import (
        load_task_plan,
        qualify_task_scene,
        prepare_task_deployment,
    )
    from embodichain.gen_sim.task_engine.hybrid import publish_hybrid

    base = run_cfg.output.parent
    text = "Place the cube on the table."
    roles = ["cube_native", "table"]
    packet = dict(
        image_sha256=hashlib.sha256(run_cfg.image.read_bytes()).hexdigest(),
        grounding=dict(
            bindings={k: [k] for k in roles},
            objects=[
                dict(
                    id=k,
                    description=k,
                    bbox=[100, 100, 200, 200] if seen or k == "table" else None,
                    provenance=(
                        "observed" if seen or k == "table" else "runtime_required"
                    ),
                )
                for k in roles
            ],
        ),
    )
    ground = base / "ground.json"
    ground.write_text(json.dumps(packet))
    op = dict(
        template="E1", object=roles[0], reference=roles[1], relation="on", quote=text
    )
    with GenSimServices(
        GenSimServicesCfg(),
        injected={
            "task_image_grounding": _ScriptedChat(
                {"operations": [op]},
                {
                    o["id"]: {"description": o["description"], "bbox": o["bbox"]}
                    for o in packet["grounding"]["objects"]
                },
            ),
            "task_interpretation": _ScriptedChat(
                {"issues": [], "source_operations": [op]}
            ),
        },
    ) as services:
        publish_hybrid(
            text,
            "place",
            run_cfg.image,
            base / "plan",
            services,
            scene_grounding=ground if seen else None,
        )
    plan = load_task_plan(base / "plan")
    scene = _provider_scene(
        base / "provider", plan, affordances=["graspable", "placeable"], properties=None
    )
    q = qualify_task_scene(
        base / "plan",
        scene,
        run_cfg.runtime,
        run_cfg.execution_policy,
        base / "qualification",
    )
    verdict = json.loads((q / "scene_qualification.json").read_text())
    assert verdict["status"] == ("accepted" if seen else "ambiguous")
    if seen:
        path = prepare_task_deployment(
            base / "plan",
            scene,
            q,
            run_cfg.runtime,
            run_cfg.execution_policy,
            base / "prepared",
        )
        assert path.exists()
        manifest = json.loads((base / "prepared/deployment_manifest.json").read_text())
        assert (
            manifest["input_revisions"]["graph_digest"] == plan["semantic_graph_sha256"]
        )
        assert manifest["runtime_evidence_status"] == "not_run"
    else:
        with pytest.raises(ValueError, match="accepted qualification"):
            prepare_task_deployment(
                base / "plan",
                scene,
                q,
                run_cfg.runtime,
                run_cfg.execution_policy,
                base / "prepared",
            )


def test_dual_arm_scene_binding_rejects_resource_alias(monkeypatch):
    from embodichain.gen_sim._run_binding import _ground_ids
    from embodichain.gen_sim.services import compat

    # Even a valid object match must not allow a resolver to alias both arms.
    monkeypatch.setattr(
        compat,
        "structured_call",
        lambda **kw: {
            "objects": {"fruit": "apple"},
            "resources": {"right": "left", "left": "left"},
        },
    )
    with pytest.raises(ValueError, match="distinct declared sides"):
        _ground_ids(
            {"objects": [{"id": "fruit", "provenance": "observed"}]},
            {"transfer": {"object": "fruit"}},
            {
                "nodes": [
                    {"call": {"resources": {"source": "right", "destination": "left"}}}
                ]
            },
            {"apple": {}},
            {"resources": [{"resource_id": "left"}, {"resource_id": "right"}]},
            services=None,
        )


def _dual_runtime(run_cfg):
    runtime = yaml.safe_load(run_cfg.runtime.read_text())
    runtime["embodiment"] = {
        "component": str(
            _ROOT
            / "embodichain/extensions/tasks/configs/components/embodiments/dual_franka_robotiq_arg2f_140_handover.yaml"
        )
    }
    run_cfg.runtime.write_text(yaml.safe_dump(runtime))
    policy = yaml.safe_load(run_cfg.execution_policy.read_text())
    policy["requires"]["embodiment_contract"] = "dual_arm_parallel_gripper"
    run_cfg.execution_policy.write_text(yaml.safe_dump(policy))


def test_legacy_configured_coordinated_target_survives_binding(run_cfg, monkeypatch):
    from embodichain.gen_sim.workflow import plan_image_task, load_task_plan
    from embodichain.gen_sim._run_binding import _bind_deployment, _load_runtime

    _dual_runtime(run_cfg)
    step = _step(task_type="E5", required_arm="none", terminal_behavior="place")
    call = dict(
        kind="registered",
        call_id="simulation.coordinated_transport",
        arguments=dict(object="source", target="tray_target"),
        resources=dict(left="left", right="right"),
    )
    proposed = dict(
        nodes=[
            dict(
                id="carry",
                step_id="step_01",
                call=call,
                depends_on=[],
                semantic=dict(
                    object="source",
                    reference="table",
                    relation="on",
                    intent=dict(relation="on", terminal_behavior="place"),
                ),
            )
        ],
        requirements=[dict(id="source", quote=run_cfg.instruction, node_ids=["carry"])],
    )
    route = dict(
        object_id="source", target_id="tray_target", world_displacement=[0.1, 0.0, 0.0]
    )
    binding = {
        "runtime_services": {
            "registered_semantic_lowerers": [
                dict(kind="coordinated_transport", routes=[route])
            ]
        },
        "profile": {
            "action_options": {
                "simulation.coordinated_transport": dict(
                    kind="coordinated_pickment", release=True
                )
            }
        },
    }
    run_cfg = _RunCfg(**{**run_cfg.to_dict(), "binding": binding})
    run_cfg.output.mkdir()
    with _services(step=step, plan=proposed) as services:
        task = plan_image_task(
            run_cfg.image,
            run_cfg.instruction,
            run_cfg.output / "task",
            services=services,
        )
        scene = run_cfg.output / "scene"
        _write_scene(scene)
        from embodichain.gen_sim.services import compat

        monkeypatch.setattr(
            compat,
            "structured_call",
            lambda **kw: dict(
                objects={"source": "cube_native", "table": "table"},
                resources={"left": "left", "right": "right"},
            ),
        )
        runtime, policy, profile = _load_runtime(run_cfg)
        path = _bind_deployment(
            run_cfg,
            scene,
            task,
            runtime,
            policy,
            profile,
            services=services,
            expected_plan_digest=load_task_plan(task)["plan_digest"],
        )
    program = json.loads((path.parent / "program.json").read_text())
    assert (
        program["program"]["items"][0]["steps"]["call"]["arguments"]["target"]
        == "tray_target"
    )
    integration = yaml.safe_load((path.parent / "integration.yaml").read_text())
    assert integration["runtime_services"]["registered_semantic_lowerers"][0][
        "routes"
    ] == [route]


@pytest.mark.parametrize("different_pose", [False, True])
def test_repeated_coordinated_release_has_unique_routes(run_cfg, different_pose):
    from embodichain.gen_sim.task_engine.hybrid import publish_hybrid
    from embodichain.gen_sim.workflow import (
        load_task_plan,
        qualify_task_scene,
        prepare_task_deployment,
    )

    _dual_runtime(run_cfg)
    base = run_cfg.output.parent
    text = "Using both arms, place the cube on the table, then repeat once."
    ops = [
        dict(
            template="E5",
            object="cube_native",
            reference="table",
            relation="on",
            quote=text,
        )
    ] * 2
    packet = dict(
        image_sha256=hashlib.sha256(run_cfg.image.read_bytes()).hexdigest(),
        grounding=dict(
            objects=[
                dict(
                    id=k, description=k, bbox=[10, 10, 200, 200], provenance="observed"
                )
                for k in ("cube_native", "table")
            ],
            bindings={k: [k] for k in ("cube_native", "table")},
        ),
    )
    ground = base / "ground.json"
    ground.write_text(json.dumps(packet))
    with GenSimServices(
        GenSimServicesCfg(),
        injected={
            "task_image_grounding": _ScriptedChat(dict(operations=ops)),
            "task_interpretation": _ScriptedChat(
                dict(issues=[], source_operations=ops)
            ),
        },
    ) as services:
        publish_hybrid(
            text,
            "repeat",
            run_cfg.image,
            base / "plan",
            services,
            scene_grounding=ground,
        )
    plan = load_task_plan(base / "plan")
    scene = _provider_scene(base / "scene", plan, affordances=None, properties=None)
    q = qualify_task_scene(
        base / "plan",
        scene,
        run_cfg.runtime,
        run_cfg.execution_policy,
        base / "qualification",
    )
    report_path = q / "scene_qualification.json"
    report = json.loads(report_path.read_text())
    assert report["status"] == "accepted"
    assert report["placements"]["call_2"] == report["placements"]["call_1"]
    if different_pose:
        # A separately qualified occurrence may choose another valid site.
        report["placements"]["call_2"]["object_target_pose"][3] += 0.05
        report["placements"]["call_2"]["displacement"][0] += 0.05
        report_path.write_text(json.dumps(report))
    path = prepare_task_deployment(
        base / "plan",
        scene,
        q,
        run_cfg.runtime,
        run_cfg.execution_policy,
        base / "deployment",
    )
    integration = yaml.safe_load((path.parent / "integration.yaml").read_text())
    routes = integration["runtime_services"]["registered_semantic_lowerers"][0][
        "routes"
    ]
    assert len(routes) == (2 if different_pose else 1)
    selectors = {(r["object_id"], r["target_id"]) for r in routes}
    assert len(selectors) == len(routes)


def _bind_authoring_plan(
    run_cfg: _RunCfg,
    monkeypatch: pytest.MonkeyPatch,
    roles: dict[str, tuple[str, str | None]],
    steps: list[tuple[str, list[str], list[dict]]],
    objects: dict[str, str],
    *,
    initial: tuple[dict, ...] = (),
    observations: list[dict] | None = None,
    scene_objects: tuple = _SCENE_OBJECTS,
    articulations: tuple = (),
    resources: dict[str, str] | None = None,
    audits: list[dict] | None = None,
) -> tuple[dict, dict, dict]:
    """Bind an authoring-only plan of intent steps to a synthetic scene.

    ``roles`` maps a role ID to its kind and owner; ``objects`` maps the plan's
    scene objects to native UIDs. Publication is covered elsewhere, so the
    plan loader returns the plan directly.

    Returns:
        The program, the integration and the lowering report.
    """
    from embodichain.gen_sim import workflow
    from embodichain.gen_sim._run_binding import _bind_deployment, _load_runtime

    root = run_cfg.output.parent
    task = root / "plan"
    task.mkdir()
    document = {
        "configuration": {
            "roles": [
                {
                    "id": role_id,
                    "kind": kind,
                    "properties": {} if owner is None else {"part_of": owner},
                }
                for role_id, (kind, owner) in roles.items()
            ],
            "descriptions": {role_id: role_id for role_id in roles},
            "requirements": [
                {
                    "consumer": "scene",
                    "key": "scene_objects",
                    "value": [
                        {
                            "id": role_id,
                            "asset_kind": (
                                "articulated"
                                if objects[role_id]
                                in {uid for uid, _, _ in articulations}
                                else "rigid"
                            ),
                        }
                        for role_id in objects
                        if roles[role_id][0] != "target"
                    ],
                }
            ],
        },
        "objectives": {
            "init": [{"predicate": "semantic_goal", "arguments": f} for f in initial]
        },
    }
    graph = {
        "schema_version": "semantic_task_graph/v1",
        "task_id": "task",
        "instruction": run_cfg.instruction,
        "nodes": [
            {
                "id": f"step_{index:02d}",
                "call": {
                    "kind": "registered",
                    "call_id": f"task_engine.intent.{verb}",
                    "arguments": {"subjects": subjects, "arms": ["auto"], **rest},
                    "resources": {},
                },
            }
            for index, (verb, subjects, rest) in enumerate(steps, 1)
        ],
    }
    (task / "semantic_task_graph.json").write_text(json.dumps(graph))
    artifacts = {"semantic_task_graph.json": "verified by the loader"}
    if observations is not None:
        (task / "image_observations.json").write_text(
            json.dumps({"initial_directions": observations})
        )
        artifacts["image_observations.json"] = "verified by the loader"
    if audits is not None:
        (task / "source_audits.json").write_text(json.dumps(audits))
        artifacts["source_audits.json"] = "verified by the loader"
    plan = {
        "schema_version": "embodichain.hybrid-authoring/v1",
        "stage": "authoring_only",
        "plan_digest": "digest",
        "instruction": run_cfg.instruction,
        "task_document": document,
        "root": str(task),
        "artifacts": artifacts,
    }
    monkeypatch.setattr(workflow, "load_task_plan", lambda path: plan)
    scene = root / "scene"
    _write_scene(scene, scene_objects, articulations)
    run_cfg.output.mkdir()
    runtime, policy, profile = _load_runtime(run_cfg)
    try:
        path = _bind_deployment(
            run_cfg,
            scene,
            task,
            runtime,
            policy,
            profile,
            services=None,
            expected_plan_digest="digest",
            resolved_bindings={
                "objects": objects,
                "resources": resources or {"default_primary": "primary_manipulator"},
            },
        )
    finally:
        report = json.loads((run_cfg.output / "intent_lowering.json").read_text())
    return (
        json.loads((path.parent / "program.json").read_text()),
        yaml.safe_load((path.parent / "integration.yaml").read_text()),
        report,
    )


def _effect(kind: str, subject: str, **fields) -> dict:
    return {"kind": kind, "subjects": [subject], **fields}


def test_lowered_region_placement_lands_on_the_requested_side(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'On the left side of the table, farther from the middle' moves the cube.

    The table spans world Y in [-0.3, 0.3] around (0.45, 0); without a source
    calibration left is world -Y. The cube starts 0.13 m from the middle.
    """
    program, _, report = _bind_authoring_plan(
        run_cfg,
        monkeypatch,
        {
            "cube": ("object", None),
            "table": ("surface", None),
            "middle": ("target", None),
        },
        [
            ("pick", ["cube"], {"effects": []}),
            (
                "place",
                ["cube"],
                {
                    "effects": [
                        _effect("relation", "cube", references=["table"], value="on"),
                        _effect(
                            "relation", "cube", references=["middle"], value="left_of"
                        ),
                        _effect(
                            "distance_change",
                            "cube",
                            references=["middle"],
                            comparison="gt",
                            epoch="initial",
                        ),
                        _effect("view_location", "cube", frame="table", lateral="left"),
                    ]
                },
            ),
        ],
        {"cube": "cube_native", "table": "table"},
        initial=(
            _effect("relation", "middle", references=["table"], value="centered_on"),
        ),
    )

    (near,) = program["program"]["items"][1]["validators"]
    x, y = 0.45 + near["displacement"][0], near["displacement"][1]
    # Left third of the table, a margin inside it, and farther from the middle.
    assert -0.3 <= y <= -0.1
    assert np.hypot(x - 0.45, y) > np.hypot(0.40 - 0.45, -0.12) + 0.03
    assert [row["status"] for row in report["steps"]] == ["lowered", "lowered"]


@pytest.mark.parametrize("reject", [False, True])
def test_open_contact_rejection_reaches_every_bound_grasp_on_request(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch, reject: bool
) -> None:
    """Physical grasp labels reject open-pad contact only when the run asks."""
    run_cfg.binding = {**run_cfg.binding, "reject_open_contact": reject}
    _, integration, _ = _bind_authoring_plan(
        run_cfg,
        monkeypatch,
        {"cube": ("object", None), "table": ("surface", None)},
        [("pick", ["cube"], {"effects": []})],
        {"cube": "cube_native", "table": "table"},
    )
    grasps = [
        affordance
        for item in integration["scene_binding"]["rigid_objects"]
        for affordance in item["affordances"]
        if affordance["kind"] == "antipodal_grasp"
    ]
    assert grasps
    assert all(grasp.get("reject_open_contact", False) is reject for grasp in grasps)


@pytest.mark.parametrize("source", ["instruction", "image_observation"])
def test_lowered_pointing_turns_the_part_and_the_placement_keeps_it(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    """A face pointing away from the robot is turned half round to face it."""
    run_cfg = _RunCfg(
        **{
            **run_cfg.to_dict(),
            "binding": {"resource_anchors": {"primary_manipulator": [0.0, 0.0]}},
        }
    )
    program, integration, report = _bind_authoring_plan(
        run_cfg,
        monkeypatch,
        {
            "cube": ("object", None),
            "face": ("object", "cube"),
            "robot": ("robot", None),
            "table": ("surface", None),
        },
        [
            ("pick", ["cube"], {"effects": []}),
            (
                "orient",
                ["cube"],
                {
                    "effects": [
                        _effect(
                            "orientation",
                            "face",
                            value="pointing_toward",
                            references=["robot"],
                        )
                    ]
                },
            ),
            (
                "place",
                ["cube"],
                {
                    "effects": [
                        _effect("relation", "cube", references=["table"], value="on")
                    ]
                },
            ),
        ],
        {"cube": "cube_native", "table": "table"},
        initial=(
            (
                _effect(
                    "orientation",
                    "face",
                    value="pointing_away_from",
                    references=["robot"],
                ),
            )
            if source == "instruction"
            else ()
        ),
        observations=(
            [{"part": "face", "direction": "away_from_robot"}]
            if source == "image_observation"
            else None
        ),
    )

    away = np.array([0.40, -0.12, 0.0]) / np.hypot(0.40, 0.12)
    (lowerer,) = [
        item
        for item in integration["runtime_services"]["registered_semantic_lowerers"]
        if item["kind"] == "axis_align"
    ]
    (direction,) = lowerer["target_axes"]
    assert direction["object_id"] == "cube"
    np.testing.assert_allclose(direction["target_axis"], -away, atol=1e-6)
    cube = next(
        item
        for item in integration["scene_binding"]["rigid_objects"]
        if item["entity_id"] == "cube"
    )
    (grasp,) = [a for a in cube["affordances"] if "internal_axis" in a]
    np.testing.assert_allclose(grasp["internal_axis"], away, atol=1e-6)
    checks = [
        validator["kind"]
        for item in program["program"]["items"]
        for validator in item["validators"]
    ]
    assert checks.count("object_axis_aligned") == 2
    # The placement keeps the half turn about world Z instead of undoing it.
    destination = next(
        a
        for item in integration["scene_binding"]["rigid_objects"]
        for a in item["affordances"]
        if a["kind"] == "support_surface"
    )
    rotation = np.asarray(destination["object_target_pose"]).reshape(4, 4)[:3, :3]
    np.testing.assert_allclose(rotation, np.diag([-1.0, -1.0, 1.0]), atol=1e-6)
    assert report["hints"] == {}
    assert report["steps"][1]["status"] == "absorbed"


def test_lowered_leaning_placement_stands_the_object_up_over_its_stand(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A flat phone put on a stand to lean is stood up, then set over the stand."""
    _, integration, report = _bind_authoring_plan(
        run_cfg,
        monkeypatch,
        {
            "phone": ("object", None),
            "stand": ("target", None),
            "table": ("surface", None),
        },
        [
            ("pick", ["phone"], {"effects": []}),
            (
                "place",
                ["phone"],
                {
                    "effects": [
                        _effect("relation", "phone", references=["stand"], value="on"),
                        _effect("orientation", "phone", value="tilted"),
                    ]
                },
            ),
        ],
        {"phone": "phone_native", "stand": "stand_native", "table": "table"},
        initial=(
            _effect("relation", "stand", references=["table"], value="on"),
            _effect("orientation", "phone", value="flat"),
        ),
        scene_objects=(
            _SCENE_OBJECTS[0],
            ("phone_native", [0.15, 0.008, 0.07], [0.40, -0.12, 0.324], "dynamic"),
            ("stand_native", [0.08, 0.10, 0.06], [0.50, 0.12, 0.37], "dynamic"),
        ),
    )

    statuses = [row["status"] for row in report["steps"]]
    assert statuses == ["lowered", "approximated"]
    assert report["steps"][0]["calls"] == ["simulation.axis_align"]
    # The stand top is narrower than the standing phone with its margins.
    (approximation,) = report["binding_approximations"]
    assert "'stand_native'" in approximation
    stand = next(
        item
        for item in integration["scene_binding"]["rigid_objects"]
        if item["entity_id"] == "stand"
    )
    (destination,) = [a for a in stand["affordances"] if a["kind"] == "support_surface"]
    rotation = np.asarray(destination["object_target_pose"]).reshape(4, 4)[:3, :3]
    # The aligned body frame's +Z is the phone's length axis: it stands up.
    np.testing.assert_allclose(rotation[:, 2], [0.0, 0.0, 1.0], atol=1e-6)


def test_lowered_held_moves_continue_from_where_the_object_is_held(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Up, down, up again: each move starts from the previous held pose."""
    _, integration, _ = _bind_authoring_plan(
        run_cfg,
        monkeypatch,
        {"cube": ("object", None), "table": ("surface", None)},
        [
            ("pick", ["cube"], {"effects": []}),
            ("move_held", ["cube"], {"effects": [], "direction": "up"}),
            ("move_held", ["cube"], {"effects": [], "direction": "down"}),
            ("move_held", ["cube"], {"effects": [], "direction": "up"}),
        ],
        {"cube": "cube_native", "table": "table"},
    )

    (lowerer,) = integration["runtime_services"]["registered_semantic_lowerers"]
    heights = [route["pose"]["position"][2] for route in lowerer["routes"]]
    assert heights[1] == pytest.approx(heights[0] - 0.08)
    assert heights[2] == pytest.approx(heights[0])
    assert len({route["target_id"] for route in lowerer["routes"]}) == 3


def test_lowering_report_lists_statements_the_plan_could_not_encode(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch
) -> None:
    statement = {"quote": "about the same distance", "reason": "no equal comparison"}
    discarded = {"quote": "slowly", "reason": "no speed"}
    _, _, report = _bind_authoring_plan(
        run_cfg,
        monkeypatch,
        {"cube": ("object", None), "table": ("surface", None)},
        [
            ("pick", ["cube"], {}),
            (
                "place",
                ["cube"],
                {
                    "effects": [
                        _effect("relation", "cube", references=["table"], value="on")
                    ]
                },
            ),
        ],
        {"cube": "cube_native", "table": "table"},
        # Neither a rejected review nor a positive reply whose citations
        # failed, which a repaired reply replaced, speaks for the plan.
        audits=[
            {"issues": [{"quote": "x", "reason": "y"}], "unencodable": [statement]},
            {"issues": [], "unencodable": [discarded], "checks": []},
            {"issues": [], "unencodable": [statement], "checks": []},
        ],
    )

    assert report["unencoded_statements"] == [statement]


def test_lowered_step_without_a_bindable_call_stops_before_deployment(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(
        ValueError, match="step_01 juggle: the verb 'juggle' has no executable call"
    ):
        _bind_authoring_plan(
            run_cfg,
            monkeypatch,
            {"cube": ("object", None), "table": ("surface", None)},
            [("juggle", ["cube"], {})],
            {"cube": "cube_native", "table": "table"},
        )
    report = json.loads((run_cfg.output / "intent_lowering.json").read_text())
    assert report["steps"][0]["status"] == "unsupported"
    assert not (run_cfg.output / "deployment").exists()


def test_lowered_two_arm_hold_carries_the_object_back_to_its_start(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both arms lift the cube and keep holding it; the two-arm call releases."""
    _dual_runtime(run_cfg)
    both = {"arms": ["left", "right"]}
    program, integration, report = _bind_authoring_plan(
        run_cfg,
        monkeypatch,
        {"cube": ("object", None), "table": ("surface", None)},
        [
            ("pick", ["cube"], both),
            (
                "move_held",
                ["cube"],
                {
                    **both,
                    "direction": "up",
                    "effects": [
                        _effect("relation", "cube", references=["table"], value="above")
                    ],
                },
            ),
        ],
        {"cube": "cube_native", "table": "table"},
        initial=(_effect("relation", "cube", references=["table"], value="on"),),
        resources={"left": "left", "right": "right"},
    )

    (item,) = program["program"]["items"]
    call = item["steps"]["call"]
    assert call["call_id"] == "simulation.coordinated_transport"
    assert call["arguments"]["target"] == "table"
    (lowerer,) = [
        item
        for item in integration["runtime_services"]["registered_semantic_lowerers"]
        if item["kind"] == "coordinated_transport"
    ]
    (route,) = lowerer["routes"]
    assert (route["object_id"], route["reference_entity_id"]) == ("cube", "table")
    # The cube lands where it started, 5 cm and 12 cm off the table centre.
    pose = np.asarray(route["relative_pose"]).reshape(4, 4)
    assert pose[:2, 3] == pytest.approx([-0.05, -0.12], abs=0.01)
    options = integration["profile"]["action_options"]
    assert options["simulation.coordinated_transport"]["release"] is True
    assert "sets it back down where it started" in (
        report["steps"][0]["approximations"][0]
    )


def test_lowered_pour_binds_the_measured_openings(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pour from a held 4 cm cup into a 20 cm bowl."""
    program, integration, _ = _bind_authoring_plan(
        run_cfg,
        monkeypatch,
        {
            "cup": ("object", None),
            "bowl": ("object", None),
            "beads": ("object", None),
            "table": ("surface", None),
        },
        [
            ("pick", ["cup"], {}),
            (
                "transfer_contents",
                ["cup"],
                {
                    "effects": [
                        _effect("transferred", "beads", references=["cup", "bowl"])
                    ]
                },
            ),
        ],
        {"cup": "cup_native", "bowl": "bowl_native", "table": "table"},
        scene_objects=(
            *_SCENE_OBJECTS[:1],
            ("cup_native", [0.04, 0.06, 0.04], [0.40, -0.12, 0.35], "dynamic"),
            ("bowl_native", [0.2, 0.06, 0.2], [0.50, 0.12, 0.35], "static"),
        ),
    )

    calls = [item["steps"]["call"] for item in program["program"]["items"]]
    assert [call.get("call_id", call["kind"]) for call in calls] == [
        "pick",
        "simulation.move_held_object",
        "simulation.pour",
    ]
    (pour,) = [
        item
        for item in integration["runtime_services"]["registered_semantic_lowerers"]
        if item["kind"] == "pour"
    ]
    assert pour["object_id"] == "cup"
    target = pour["target"]
    assert target["receiver_id"] == "bowl"
    # The cup's 4 cm top encloses a 2.8 cm mouth radius; the 20 cm bowl top
    # inscribes a 10 cm opening radius (no robot side is known here to
    # narrow it toward).
    assert target["mouth_radius"] == pytest.approx(0.02 * math.sqrt(2), rel=1e-3)
    assert target["receiver_radius"] == pytest.approx(0.1, rel=1e-3)
    assert "simulation.pour" in integration["profile"]["action_options"]
    assert "simulation.pour" not in integration["profile"]["effect_monitors"]


def test_lowered_press_on_a_part_without_a_joint_presses_its_owner_top(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The plan presses a button; the scene generated a rigid cube without it."""
    program, integration, report = _bind_authoring_plan(
        run_cfg,
        monkeypatch,
        {
            "cube": ("object", None),
            "button": ("object", "cube"),
            "table": ("surface", None),
        },
        [
            (
                "press",
                ["button"],
                {"effects": [_effect("actuated", "button", value="pressed")]},
            )
        ],
        {"cube": "cube_native", "table": "table"},
    )

    (item,) = program["program"]["items"]
    assert item["steps"]["call"]["arguments"] == {"object": "cube"}
    (lowerer,) = integration["runtime_services"]["registered_semantic_lowerers"]
    (point,) = lowerer["press_points"]
    # Downward onto the top centre of the 4 cm cube, in its own frame.
    assert point["object"] == "cube"
    assert point["press_axis"] == pytest.approx([0.0, 0.0, -1.0])
    assert point["press_position"] == pytest.approx([0.0, 0.0, 0.02], abs=1e-6)
    # The press installs no effect contract, so it selects no monitor.
    assert "simulation.press" in integration["profile"]["action_options"]
    assert "simulation.press" not in integration["profile"]["effect_monitors"]
    assert "pressing 'button' is approximated" in report["binding_approximations"][0]


@pytest.mark.parametrize("right_travel", [0.004, 0.008])
def test_lowered_presses_of_two_keys_bind_two_press_targets(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch, right_travel: float
) -> None:
    """Each pressed key of one generated pad is pressed through its own link."""
    from functools import partial

    from embodichain.gen_sim import _articulated_parts

    from .test_articulated_parts import _write_two_key_pad

    # Two keys are two candidate joints; the task model matches them by name.
    monkeypatch.setattr(
        _articulated_parts,
        "_operated_joint",
        lambda joints, mechanism, part, description, services: next(
            joint for joint in joints if joint["child"] == part
        ),
    )
    down = {"direction": "down"}
    program, integration, _ = _bind_authoring_plan(
        run_cfg,
        monkeypatch,
        {
            "pad": ("object", None),
            "left_key": ("object", "pad"),
            "right_key": ("object", "pad"),
            "table": ("surface", None),
        },
        [
            (
                "press",
                [key],
                {"effects": [_effect("actuated", key, value="pressed")], **down},
            )
            for key in ("left_key", "right_key")
        ],
        {"pad": "pad", "table": "table"},
        articulations=(
            (
                "pad",
                partial(_write_two_key_pad, right_travel=right_travel),
                [0.45, 0.0, 0.32],
            ),
        ),
    )

    calls = [item["steps"]["call"] for item in program["program"]["items"]]
    assert [call["arguments"]["object"] for call in calls] == ["left_key", "right_key"]
    links = {
        link["entity_id"]: link["native_link_name"]
        for link in integration["scene_binding"]["links"]
    }
    assert links == {"left_key": "left_key", "right_key": "right_key"}
    (lowerer,) = integration["runtime_services"]["registered_semantic_lowerers"]
    # Each key is pressed down on its own top, in its own link frame.
    for point in lowerer["press_points"]:
        assert point["press_axis"] == pytest.approx([0.0, 0.0, -1.0])
        assert point["press_position"] == pytest.approx([0.0, 0.0, 0.01], abs=1e-6)
    assert [point["object"] for point in lowerer["press_points"]] == [
        "left_key",
        "right_key",
    ]
    # Each key is pressed as far as it sinks plus the 5 mm overtravel, so keys
    # that sink by different amounts keep their own strokes.
    assert [point["press_distance"] for point in lowerer["press_points"]] == (
        pytest.approx([0.009, right_travel + 0.005])
    )
    options = integration["profile"]["action_options"]["simulation.press"]
    assert "press_distance" not in options


def test_lowered_drawer_steps_bind_the_generated_drawer_link(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pull a generated cabinet's drawer open and put the cube inside it."""
    from .test_articulated_parts import _write_drawer_cabinet

    program, integration, report = _bind_authoring_plan(
        run_cfg,
        monkeypatch,
        {
            "cabinet": ("object", None),
            "drawer": ("object", "cabinet"),
            "cube": ("object", None),
            "table": ("surface", None),
        },
        [
            ("grasp", ["drawer"], {"effects": [{"kind": "held", "arms": ["auto"]}]}),
            (
                "articulate",
                ["drawer"],
                {
                    "effects": [
                        _effect(
                            "articulated", "drawer", mechanism="slide", value="open"
                        )
                    ]
                },
            ),
            ("pick", ["cube"], {}),
            (
                "place",
                ["cube"],
                {
                    "effects": [
                        _effect(
                            "relation", "cube", references=["drawer"], value="inside"
                        )
                    ]
                },
            ),
        ],
        {"cabinet": "cabinet", "cube": "cube_native", "table": "table"},
        articulations=(("cabinet", _write_drawer_cabinet, [0.45, 0.15, 0.32]),),
    )

    slide, _, place = (item["steps"] for item in program["program"]["items"])
    assert slide["call"]["arguments"] == {"handle": "drawer"}
    (link,) = integration["scene_binding"]["links"]
    assert (link["entity_id"], link["articulation_id"], link["native_link_name"]) == (
        "drawer",
        "cabinet",
        "drawer",
    )
    (lowerer,) = [
        item
        for item in integration["runtime_services"]["registered_semantic_lowerers"]
        if item["kind"] == "articulation_link_slide"
    ]
    # The drawer slides out along +X; the runtime's axis points into the asset.
    assert lowerer["link_entity_id"] == "drawer"
    assert lowerer["translation_axis"] == pytest.approx([-1.0, 0.0, 0.0])
    options = integration["profile"]["action_options"]
    assert options["simulation.articulation_link_slide"]["direction"] == "pull"
    assert "simulation.articulation_link_slide" not in (
        integration["profile"]["effect_monitors"]
    )
    # The cube lands on the drawer's floor, declared on the drawer link.
    (container,) = link["affordances"]
    assert place["call"]["inside"] == container["entity_id"]
    (validator,) = [
        item
        for item in program["program"]["items"][2]["validators"]
        if item["kind"] == "object_relative_position"
    ]
    assert validator["reference"] == "drawer"
    assert report["steps"][1]["status"] == "approximated"


def test_lowered_held_move_keeps_an_earlier_level_turn(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lay a standing bar flat, then carry it above the plate: it stays flat."""
    from scipy.spatial.transform import Rotation

    _, integration, _ = _bind_authoring_plan(
        run_cfg,
        monkeypatch,
        {
            "bar": ("object", None),
            "plate": ("object", None),
            "table": ("surface", None),
        },
        [
            ("pick", ["bar"], {"effects": []}),
            (
                "orient",
                ["bar"],
                {"effects": [_effect("orientation", "bar", value="flat")]},
            ),
            (
                "move_held",
                ["bar"],
                {
                    "effects": [
                        _effect("relation", "bar", references=["plate"], value="above")
                    ]
                },
            ),
        ],
        {"bar": "bar_native", "plate": "plate_native", "table": "table"},
        scene_objects=(
            *_SCENE_OBJECTS[:1],
            ("bar_native", [0.04, 0.15, 0.04], [0.40, -0.12, 0.395], "dynamic"),
            ("plate_native", [0.12, 0.02, 0.12], [0.50, 0.12, 0.33], "static"),
        ),
    )

    (lowerer,) = [
        item
        for item in integration["runtime_services"]["registered_semantic_lowerers"]
        if item["kind"] == "move_held_object"
    ]
    flat, above = (route["pose"] for route in lowerer["routes"])
    turned = Rotation.from_quat(flat["quaternion_xyzw"]).as_matrix()
    # The flat turn lays the bar's length axis level ...
    assert abs(turned[2, 2]) < 0.05
    # ... and the carry above the plate keeps it.
    assert np.asarray(above["world_orientation"]).reshape(3, 3) == pytest.approx(
        turned, abs=1e-6
    )


def test_lowered_held_move_keeps_a_level_turn_made_after_an_upright_one(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stand the bar up, lay it flat, then carry it above the plate: it stays flat.

    The pick stands the bar up by axis alignment; the later flat turn, not the
    alignment, gives the posture the carry keeps.
    """
    from scipy.spatial.transform import Rotation

    program, integration, _ = _bind_authoring_plan(
        run_cfg,
        monkeypatch,
        {
            "bar": ("object", None),
            "plate": ("object", None),
            "table": ("surface", None),
        },
        [
            ("pick", ["bar"], {"effects": []}),
            (
                "orient",
                ["bar"],
                {"effects": [_effect("orientation", "bar", value="upright")]},
            ),
            (
                "orient",
                ["bar"],
                {"effects": [_effect("orientation", "bar", value="flat")]},
            ),
            (
                "move_held",
                ["bar"],
                {
                    "effects": [
                        _effect("relation", "bar", references=["plate"], value="above")
                    ]
                },
            ),
        ],
        {"bar": "bar_native", "plate": "plate_native", "table": "table"},
        scene_objects=(
            *_SCENE_OBJECTS[:1],
            ("bar_native", [0.04, 0.15, 0.04], [0.40, -0.12, 0.395], "dynamic"),
            ("plate_native", [0.12, 0.02, 0.12], [0.50, 0.12, 0.33], "static"),
        ),
    )

    (lowerer,) = [
        item
        for item in integration["runtime_services"]["registered_semantic_lowerers"]
        if item["kind"] == "move_held_object"
    ]
    assert not any(
        validator["kind"] == "object_upright"
        for item in program["program"]["items"][-2:]
        for validator in item.get("validators", [])
    )
    flat, above = (route["pose"] for route in lowerer["routes"])
    turned = Rotation.from_quat(flat["quaternion_xyzw"]).as_matrix()
    assert abs(turned[2, 2]) < 0.05
    assert np.asarray(above["world_orientation"]).reshape(3, 3) == pytest.approx(
        turned, abs=1e-6
    )


def test_lowered_relative_placement_keeps_an_earlier_turn(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lay a standing bar flat, then put it left of the block: it stays flat.

    The placement keeps the held orientation instead of taking the block's,
    and its offset is measured on the flat bar, laid along the view's
    left-right axis: half its 15 cm length, the 2 cm gap and half the 4 cm
    block to the side, its bottom 5 mm above the block's.
    """
    program, integration, _ = _bind_authoring_plan(
        run_cfg,
        monkeypatch,
        {
            "bar": ("object", None),
            "block": ("object", None),
            "table": ("surface", None),
        },
        [
            ("pick", ["bar"], {"effects": []}),
            (
                "orient",
                ["bar"],
                {"effects": [_effect("orientation", "bar", value="flat")]},
            ),
            (
                "place",
                ["bar"],
                {
                    "effects": [
                        _effect(
                            "relation", "bar", references=["block"], value="left_of"
                        )
                    ]
                },
            ),
        ],
        {"bar": "bar_native", "block": "block_native", "table": "table"},
        scene_objects=(
            *_SCENE_OBJECTS[:1],
            ("bar_native", [0.04, 0.15, 0.04], [0.40, -0.12, 0.395], "dynamic"),
            ("block_native", [0.04, 0.04, 0.04], [0.50, 0.12, 0.34], "dynamic"),
        ),
    )

    options = integration["profile"]["action_options"]["simulation.place_relative"]
    assert options["preserve_current_object_orientation"] is True
    (place,) = [
        item
        for item in program["program"]["items"]
        if item["steps"]["call"].get("call_id") == "simulation.place_relative"
    ]
    (near,) = [
        validator
        for validator in place["validators"]
        if validator["kind"] == "object_near_relative_target"
    ]
    # The flat turn levels the bar's measured length axis, to within a
    # fraction of a degree; standing, the offset would be [0, -0.06, 0.06].
    assert near["displacement"] == pytest.approx([0.0, -0.115, 0.005], abs=2e-3)


def test_lowered_repeated_relative_placements_bind_one_route_each(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Put the cube left of the block twice: each placement keeps its route."""
    left_of_block = {
        "effects": [_effect("relation", "cube", references=["block"], value="left_of")]
    }

    program, integration, _ = _bind_authoring_plan(
        run_cfg,
        monkeypatch,
        {
            "cube": ("object", None),
            "block": ("object", None),
            "table": ("surface", None),
        },
        [
            ("pick", ["cube"], {}),
            ("place", ["cube"], left_of_block),
            ("pick", ["cube"], {}),
            ("place", ["cube"], left_of_block),
        ],
        {"cube": "cube_native", "block": "block_native", "table": "table"},
        scene_objects=(
            *_SCENE_OBJECTS,
            ("block_native", [0.04, 0.04, 0.04], [0.50, 0.12, 0.34], "dynamic"),
        ),
    )

    stages = [
        item["steps"]["call"]["arguments"].get("stage_id")
        for item in program["program"]["items"]
        if item["steps"]["call"].get("call_id") == "simulation.place_relative"
    ]
    assert stages == ["step_02", "step_04"]
    (lowerer,) = [
        item
        for item in integration["runtime_services"]["registered_semantic_lowerers"]
        if item["kind"] == "place_relative"
    ]
    assert [route["stage_id"] for route in lowerer["routes"]] == stages


def test_lowered_objects_put_in_one_tray_leave_each_other_room(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two cubes put in one 18 x 10 cm tray both keep 2 cm from its edges.

    Placed one at a time, the first cube takes the free point nearest the
    preferred side and the second keeps only 5 mm from it. The first now
    leaves the second room for the same 2 cm.
    """

    def inside_tray(subject: str) -> dict:
        return {
            "effects": [
                _effect("relation", subject, references=["tray"], value="inside")
            ]
        }

    program, _, _ = _bind_authoring_plan(
        run_cfg,
        monkeypatch,
        {
            "cube_a": ("object", None),
            "cube_b": ("object", None),
            "tray": ("object", None),
            "table": ("surface", None),
        },
        [
            ("pick", ["cube_a"], {}),
            ("place", ["cube_a"], inside_tray("cube_a")),
            ("pick", ["cube_b"], {}),
            ("place", ["cube_b"], inside_tray("cube_b")),
        ],
        {"cube_a": "cube_a", "cube_b": "cube_b", "tray": "tray", "table": "table"},
        scene_objects=(
            *_SCENE_OBJECTS[:1],
            ("tray", [0.18, 0.02, 0.10], [0.45, 0.0, 0.33], "static"),
            ("cube_a", [0.04, 0.04, 0.04], [0.40, -0.12, 0.34], "dynamic"),
            ("cube_b", [0.04, 0.04, 0.04], [0.40, 0.12, 0.34], "dynamic"),
        ),
    )

    first, second = (
        validator["displacement"]
        for item in program["program"]["items"]
        for validator in item.get("validators", [])
        if validator["kind"] == "object_near_relative_target"
    )
    # Cube origins in the level tray's frame: 2 cm from each edge of the
    # 18 x 10 cm top, and their 2.83 cm footprint radii plus 2 cm apart.
    for x, y, _ in (first, second):
        assert abs(x) <= 0.05 + 1e-6
        assert abs(y) <= 0.01 + 1e-6
    apart = math.hypot(first[0] - second[0], first[1] - second[1])
    assert apart >= 2 * 0.02 * math.sqrt(2) + 0.02 - 1e-6


def test_lowered_placement_turns_an_object_to_fit_and_keeps_the_turn(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 16 cm stick fits a 10 x 20 cm tray only turned a quarter turn.

    Without the turn it would be set down over the tray top. Put on the table
    afterwards, it keeps the turn rather than being turned back.
    """
    program, integration, report = _bind_authoring_plan(
        run_cfg,
        monkeypatch,
        {
            "stick": ("object", None),
            "tray": ("object", None),
            "table": ("surface", None),
        },
        [
            ("pick", ["stick"], {}),
            (
                "place",
                ["stick"],
                {
                    "effects": [
                        _effect(
                            "relation", "stick", references=["tray"], value="inside"
                        )
                    ]
                },
            ),
            ("pick", ["stick"], {}),
            (
                "place",
                ["stick"],
                {
                    "effects": [
                        _effect("relation", "stick", references=["table"], value="on")
                    ]
                },
            ),
        ],
        {"stick": "stick", "tray": "tray", "table": "table"},
        scene_objects=(
            *_SCENE_OBJECTS[:1],
            ("tray", [0.10, 0.02, 0.20], [0.45, 0.0, 0.33], "static"),
            ("stick", [0.16, 0.03, 0.03], [0.40, -0.20, 0.335], "dynamic"),
        ),
    )

    quarter_turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    destinations = [
        np.asarray(affordance["object_target_pose"]).reshape(4, 4)
        for item in integration["scene_binding"]["rigid_objects"]
        for affordance in item["affordances"]
        if affordance["entity_id"].startswith("gensim_destination_")
    ]
    assert len(destinations) == 2
    for pose in destinations:
        np.testing.assert_allclose(pose[:3, :3], quarter_turn, atol=1e-6)
    (note,) = report["binding_approximations"]
    assert "'stick' is turned 90 degrees counterclockwise" in note
    # The turned stick keeps 2 cm from the ends of the tray top.
    into_tray, _ = (
        validator["displacement"]
        for item in program["program"]["items"]
        for validator in item.get("validators", [])
        if validator["kind"] == "object_near_relative_target"
    )
    assert abs(into_tray[1]) <= 0.02 + 1e-6


def test_lowered_placement_does_not_turn_away_a_held_pointing(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stick pointed while held is not turned to fit the tray it is put in.

    Its tip, pointing away from the robot, is turned toward it while held.
    Lengthwise the stick fits the 10 x 20 cm tray only turned, which would
    point the tip elsewhere: it is set down over the tray top instead.
    """
    from scipy.spatial.transform import Rotation

    run_cfg = _RunCfg(
        **{
            **run_cfg.to_dict(),
            "binding": {"resource_anchors": {"primary_manipulator": [0.0, 0.0]}},
        }
    )
    _, integration, report = _bind_authoring_plan(
        run_cfg,
        monkeypatch,
        {
            "stick": ("object", None),
            "tip": ("object", "stick"),
            "tray": ("object", None),
            "robot": ("robot", None),
            "table": ("surface", None),
        },
        [
            ("pick", ["stick"], {"effects": []}),
            (
                "move_held",
                ["stick"],
                {
                    "effects": [
                        _effect("relation", "stick", references=["tray"], value="above")
                    ]
                },
            ),
            (
                "orient",
                ["stick"],
                {
                    "effects": [
                        _effect(
                            "orientation",
                            "tip",
                            value="pointing_toward",
                            references=["robot"],
                        )
                    ]
                },
            ),
            (
                "place",
                ["stick"],
                {
                    "effects": [
                        _effect(
                            "relation", "stick", references=["tray"], value="inside"
                        )
                    ]
                },
            ),
        ],
        {"stick": "stick", "tray": "tray", "table": "table"},
        initial=(
            _effect(
                "orientation", "tip", value="pointing_away_from", references=["robot"]
            ),
        ),
        scene_objects=(
            *_SCENE_OBJECTS[:1],
            ("tray", [0.10, 0.02, 0.20], [0.45, 0.0, 0.33], "static"),
            ("stick", [0.16, 0.03, 0.03], [0.40, -0.20, 0.335], "dynamic"),
        ),
    )

    (lowerer,) = [
        item
        for item in integration["runtime_services"]["registered_semantic_lowerers"]
        if item["kind"] == "move_held_object"
    ]
    pointed = Rotation.from_quat(
        lowerer["routes"][-1]["pose"]["quaternion_xyzw"]
    ).as_matrix()
    (destination,) = [
        affordance
        for item in integration["scene_binding"]["rigid_objects"]
        for affordance in item["affordances"]
        if affordance["entity_id"].startswith("gensim_destination_")
    ]
    # The tray is level and unturned: its frame is the world's.
    rotation = np.asarray(destination["object_target_pose"]).reshape(4, 4)[:3, :3]
    np.testing.assert_allclose(rotation, pointed, atol=1e-6)
    (note,) = report["binding_approximations"]
    assert "'tray' cannot hold the object" in note


def _lined_bin(handle: bool = False, liner: bool = True) -> trimesh.Trimesh:
    """Return a 30 cm open bin, 25 cm tall, Y-up, whose liner hides its floor.

    The liner sags from 10 cm at the walls to 4 cm at the centre: too steep to
    be measured as floor, and higher than an object let go on the floor. With
    ``handle``, a bar 35 cm up spans the bin over its middle. Without
    ``liner``, the 1 cm thick floor is open.
    """
    from trimesh.transformations import translation_matrix

    parts = [
        trimesh.creation.box(
            [0.30, 0.01, 0.30], transform=translation_matrix([0, 0.005, 0])
        )
    ]
    for side in (-0.145, 0.145):
        parts.append(
            trimesh.creation.box(
                [0.01, 0.25, 0.30], transform=translation_matrix([side, 0.125, 0])
            )
        )
        parts.append(
            trimesh.creation.box(
                [0.30, 0.25, 0.01], transform=translation_matrix([0, 0.125, side])
            )
        )
    if handle:
        parts.append(
            trimesh.creation.box(
                [0.30, 0.01, 0.02], transform=translation_matrix([0, 0.345, 0])
            )
        )
        for side in (-0.145, 0.145):
            parts.append(
                trimesh.creation.box(
                    [0.01, 0.10, 0.02], transform=translation_matrix([side, 0.30, 0])
                )
            )
    if not liner:
        return trimesh.util.concatenate(parts)
    rim = [[x, 0.10, z] for x, z in ((-0.14, -0.14), (0.14, -0.14), (0.14, 0.14))]
    liner = trimesh.Trimesh(
        vertices=[*rim, [-0.14, 0.10, 0.14], [0.0, 0.04, 0.0]],
        faces=[[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
    )
    return trimesh.util.concatenate([*parts, liner])


def test_lowered_object_let_go_over_a_bin_is_checked_inside_it(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bottle let go over a lined bin passes once it lies anywhere inside.

    The liner leaves no measured floor, so the bottle is set down over the bin
    top and falls in. Its check is that it ends inside the bin, not that it
    stays where it was let go; resting on the bin top or beside the bin fails.
    """
    program, integration, report = _bind_authoring_plan(
        run_cfg,
        monkeypatch,
        {
            "bottle": ("object", None),
            "bin": ("object", None),
            "table": ("surface", None),
        },
        [
            ("pick", ["bottle"], {}),
            (
                "place",
                ["bottle"],
                {
                    "effects": [
                        _effect(
                            "relation", "bottle", references=["bin"], value="inside"
                        )
                    ]
                },
            ),
        ],
        {"bottle": "bottle", "bin": "bin", "table": "table"},
        scene_objects=(
            *_SCENE_OBJECTS[:1],
            ("bin", _lined_bin(), [0.45, 0.10, 0.32], "static"),
            ("bottle", [0.06, 0.20, 0.06], [0.40, -0.20, 0.42], "dynamic"),
        ),
    )

    (note,) = report["binding_approximations"]
    assert "'bin' cannot hold the object" in note and "over its top" in note
    (check,) = program["program"]["items"][1]["validators"]
    assert check["kind"] == "object_relative_position"
    assert (check["reference"], check["reference_frame"]) == ("bin", "parent")

    def inside(position: list[float]) -> bool:
        error = np.abs(np.subtract(position, check["position_offset"]))
        return bool(np.all(error < np.asarray(check["position_tolerance"])))

    # Bottle origins in the bin frame. Let go 2 cm over the rim, the upright
    # bottle would rest on it with its origin 35 cm up.
    (destination,) = [
        affordance
        for item in integration["scene_binding"]["rigid_objects"]
        for affordance in item["affordances"]
        if affordance["entity_id"].startswith("gensim_destination_")
    ]
    release = np.asarray(destination["object_target_pose"]).reshape(4, 4)[:3, 3]
    assert release[2] == pytest.approx(0.37)
    assert not inside([*release[:2], 0.35])
    # Lying on the liner off centre, or standing on the floor in a corner.
    assert inside([0.06, -0.04, 0.08])
    assert inside([0.10, 0.10, 0.11])
    # Fallen over beside the bin, on the table.
    assert not inside([0.20, 0.0, 0.03])


def _inside_checks(
    tmp_path: Path, container: trimesh.Trimesh, regions: list[tuple[Any, Any]]
) -> list[dict[str, list[float]]]:
    """Return the inside checks of an upright bottle let go over a container.

    Args:
        tmp_path: Directory to write the scene in.
        container: Y-up container mesh.
        regions: Placement regions in the world frame, each with its preferred
            point, as the binder gives them.
    """
    from embodichain.gen_sim._run_binding import _FLOOR_HEIGHT_TOLERANCE_M, _placement

    _write_scene(
        tmp_path,
        (
            *_SCENE_OBJECTS[:1],
            ("bin", container, [0.45, 0.10, 0.32], "static"),
            ("bottle", [0.06, 0.20, 0.06], [0.40, -0.20, 0.42], "dynamic"),
        ),
    )
    export = tmp_path / "scene_export"
    scene = json.loads((export / "scene_config.json").read_text())
    entries = {
        entry["uid"]: entry for entry in (*scene["background"], *scene["rigid_object"])
    }
    checks = []
    for region, preferred in regions:
        check: dict[str, list[float]] = {}
        _placement(
            entries["bottle"],
            entries["bin"],
            export,
            [],
            preferred_xy=preferred,
            region=region,
            closest_landing=[],
            # As a lowered placement measures the floor, below a 2 cm release.
            floor_tolerance=_FLOOR_HEIGHT_TOLERANCE_M,
            clear_above=0.02,
            inside_check=check,
        )
        checks.append(check)
    return checks


def _inside(check: dict[str, list[float]], position: list[float]) -> bool:
    """Return whether an origin in the container frame passes an inside check."""
    error = np.abs(np.subtract(position, check["position_offset"]))
    return bool(np.all(error < np.asarray(check["position_tolerance"])))


def test_inside_check_keeps_the_placement_region(tmp_path: Path) -> None:
    """A bottle let go over part of a lined bin is checked in that part.

    The part is the left half of the bin, or the bin away from its centre, as
    a placement farther from a point at the centre asks.
    """
    from shapely.geometry import Point, box

    whole, left, away = _inside_checks(
        tmp_path,
        _lined_bin(),
        [
            (None, None),
            (box(0.30, -0.05, 0.45, 0.25), (0.40, 0.10)),
            (
                box(0.30, -0.05, 0.60, 0.25).difference(Point(0.45, 0.10).buffer(0.08)),
                (0.35, 0.10),
            ),
        ],
    )

    # Origins in the bin frame, the bottle lying on the liner.
    assert _inside(whole, [0.06, 0.0, 0.08]) and _inside(whole, [-0.06, 0.0, 0.08])
    assert _inside(whole, [0.0, 0.0, 0.08])
    assert not _inside(left, [0.06, 0.0, 0.08])
    assert _inside(left, [-0.06, 0.0, 0.08])
    # Rolled back to the centre, it fails; the box stays clear of the disc.
    assert not _inside(away, [0.0, 0.0, 0.08])
    offset, tolerance = (
        np.asarray(away[key][:2]) for key in ("position_offset", "position_tolerance")
    )
    assert np.all(tolerance > 0.01)
    assert not box(*(offset - tolerance), *(offset + tolerance)).intersects(
        Point(0.0, 0.0).buffer(0.08 - 1e-6)
    )


def test_inside_check_fails_an_object_tipped_over_on_a_handle(
    tmp_path: Path,
) -> None:
    """A bottle let go upright over a bin handle fails lying across it.

    Lying down, its origin is lower than standing on the handle, but higher
    than anywhere in the bin.
    """
    (check,) = _inside_checks(tmp_path, _lined_bin(handle=True), [(None, None)])

    # Origins in the bin frame: the handle top is 35 cm up.
    assert not _inside(check, [0.0, 0.0, 0.38])
    # Standing on the floor in a corner, or lying on the liner.
    assert _inside(check, [0.10, 0.10, 0.11])
    assert _inside(check, [0.06, -0.04, 0.08])


@pytest.mark.parametrize("listed", [False, True])
def test_container_placement_lists_heights_to_let_go_at(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch, listed: bool
) -> None:
    """A bottle put in an open bin lands on its floor and may be let go higher.

    On request the binder lists heights 2 cm apart from the floor landing up to
    the handle top, from which the bottle is let go over the bin. Raising the
    release moves the bin target up and checks that the bottle ends inside the
    bin, wherever it rolls, instead of at its landing.
    """
    from embodichain.gen_sim._run_binding import (
        _RELEASE_HEIGHTS_FILE,
        _checked_deployment,
    )
    from embodichain.gen_sim._run_release import _raise_release

    policy = yaml.safe_load(run_cfg.execution_policy.read_text())
    policy["motion"]["exclude_touched_obstacles"] = True
    run_cfg.execution_policy.write_text(yaml.safe_dump(policy))
    run_cfg.binding = {
        **run_cfg.binding,
        "collision_world": True,
        "used_object_obstacles": True,
        "lowest_reachable_release": listed,
    }
    program, integration, _ = _bind_authoring_plan(
        run_cfg,
        monkeypatch,
        {
            "bottle": ("object", None),
            "bin": ("object", None),
            "table": ("surface", None),
        },
        [
            ("pick", ["bottle"], {}),
            (
                "place",
                ["bottle"],
                {
                    "effects": [
                        _effect(
                            "relation", "bottle", references=["bin"], value="inside"
                        )
                    ]
                },
            ),
        ],
        {"bottle": "bottle", "bin": "bin", "table": "table"},
        scene_objects=(
            *_SCENE_OBJECTS[:1],
            ("bin", _lined_bin(handle=True, liner=False), [0.45, 0.10, 0.32], "static"),
            ("bottle", [0.06, 0.20, 0.06], [0.40, -0.20, 0.42], "dynamic"),
        ),
    )
    root = run_cfg.output / "deployment"
    (landing,) = program["program"]["items"][1]["validators"]
    assert landing["kind"] == "object_near_relative_target"
    assert (root / _RELEASE_HEIGHTS_FILE).is_file() is listed
    if not listed:
        return
    listed_heights = json.loads((root / _RELEASE_HEIGHTS_FILE).read_text())
    # The heights raise the release, which is already 2 cm above the landing.
    assert listed_heights["release_clearance"] == pytest.approx(0.02)
    (placement,) = listed_heights["placements"]
    assert (placement["object"], placement["container"]) == ("bottle", "bin")
    # The bottle lands 1 mm above the floor with its origin 11.1 cm up, and
    # clears the 35 cm handle with its origin at 45 cm.
    assert placement["heights"] == pytest.approx(
        [0.02 * k for k in range(17)] + [0.339]
    )
    # The check of its landing, and the one a later carry of the bin repeats.
    pair, retained = placement["validators"]
    assert pair[0] == landing
    assert retained[0]["kind"] == "object_relative_position"
    assert retained[1] == pair[1]

    def target() -> list[float]:
        (affordance,) = [
            item
            for entity in yaml.safe_load((root / "integration.yaml").read_text())[
                "scene_binding"
            ]["rigid_objects"]
            for item in entity["affordances"]
            if item["entity_id"] == placement["affordance"]
        ]
        return affordance["object_target_pose"]

    # Let go 2 cm above its landing.
    landed = target()
    assert landed[11] == pytest.approx(0.131)
    _raise_release(root, placement, 0.08, call="pick", labels=100)
    assert target() == pytest.approx([*landed[:11], landed[11] + 0.08, *landed[12:]])
    # The pick screens the grasp labels the height was chosen with.
    options = yaml.safe_load((root / "integration.yaml").read_text())["profile"]
    assert options["action_options"]["pick"]["max_screened_labels"] == 100
    (check,) = json.loads((root / "program.json").read_text())["program"]["items"][1][
        "validators"
    ]
    assert check == pair[1]
    assert check["kind"] == "object_relative_position"
    # Lying on the floor beside the handle, or standing in a corner, it is in;
    # lying across the handle, it is not.
    assert _inside(check, [0.06, 0.08, 0.04]) and _inside(check, [0.10, 0.10, 0.11])
    assert not _inside(check, [0.0, 0.0, 0.38])
    task = yaml.safe_load((root / "task.yaml").read_text())
    fingerprint, _ = _checked_deployment(
        root,
        task,
        yaml.safe_load((root / "integration.yaml").read_text())["scene_binding"],
        yaml.safe_load((root / "embodiment.yaml").read_text())["skill_profile"],
    )
    graph = json.loads((root / "semantic_task_graph.json").read_text())
    assert fingerprint != graph["integration_fingerprint"]


@pytest.mark.parametrize(
    "accepted,lowest",
    [({0}, 0), ({1, 4, 7}, 1), ({4}, 4), ({7}, 7), (set(), None)],
)
def test_release_height_probes_in_order_even_when_reachability_has_gaps(
    accepted: set[int], lowest: int | None
) -> None:
    """A reachable middle height may be followed by an unreachable top."""
    from embodichain.gen_sim._run_release import _probed

    heights = [0.02 * k for k in range(8)]
    index, rows = _probed(
        lambda height: (
            heights.index(height) in accepted,
            ["no grasp clears the walls"],
        ),
        heights,
    )
    assert index == lowest
    assert [row["height"] for row in rows] == heights[
        : None if lowest is None else lowest + 1
    ]
    # Why a height failed is kept with it.
    assert all(("messages" in row) is not row["planned"] for row in rows)


def test_release_probe_raises_the_place_target_along_the_container_vertical(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A probe raises the place target and the pose above it, nothing else.

    They are raised along the vertical of the bin, as the deployment target is
    raised in the bin frame, and the pick screens the grasp labels it is given.
    A pick that does not screen the approach of the place is not probed: it
    would plan at any height.
    """
    from dataclasses import dataclass, replace

    import torch

    from embodichain.gen_sim import _run_release
    from embodichain.lab.sim.atomic_skills import goals
    from embodichain.lab.sim.atomic_skills.goals import SceneEntityPose
    from embodichain.lab.sim.atomic_skills.policies import MotionPolicy
    from embodichain.lab.sim.atomic_skills.primitives.pick_up import PickUpOptions

    @dataclass(frozen=True)
    class Invocation:
        skill_options: PickUpOptions
        motion_policy: MotionPolicy = MotionPolicy(
            strategy="motion_gen",
            exclude_touched_obstacles=True,
            dynamic_obstacle_fallback=True,
        )

    # The bin is turned a quarter turn about x, so its vertical is world -y.
    turned = torch.eye(4).unsqueeze(0)
    turned[0, :3, :3] = torch.tensor([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
    monkeypatch.setattr(goals, "resolve_pose_goal", lambda value, *_, **__: turned)
    planned = []

    class Engine:
        motion_generator = SimpleNamespace(
            supports_dynamic_collision_world=True,
            supports_joint_trajectory_validation=True,
            dynamic_collision_entity_ids=("bin",),
        )

        def resolve(self, invocation: Invocation) -> Invocation:
            return invocation

        def plan_request(self, request: Invocation, context: Any) -> Any:
            planned.append(request)
            return SimpleNamespace(
                plan_success=torch.tensor([False]),
                diagnostics=SimpleNamespace(messages=("no grasp",)),
            )

    target = "gensim_destination_step_02"
    options = PickUpOptions(
        downstream_object_target_poses=(
            SceneEntityPose(target, world_displacement=torch.tensor([0, 0, 0.05])),
            SceneEntityPose(target),
            SceneEntityPose("gensim_destination_step_04"),
        ),
        screen_downstream_approach=True,
    )
    placement = {"affordance": target, "container": "bin"}
    context = SimpleNamespace(scene=SimpleNamespace(collision_entity_ids=("bin",)))
    with pytest.raises(ValueError, match="live container collision"):
        _run_release._release_probe(
            SimpleNamespace(engine=Engine()),
            Invocation(
                options,
                MotionPolicy(strategy="motion_gen", exclude_touched_obstacles=False),
            ),
            context,
            placement,
            labels=40,
        )
    probe, _ = _run_release._release_probe(
        SimpleNamespace(engine=Engine()),
        Invocation(options),
        context,
        placement,
        labels=40,
    )

    assert probe(0.1) == (False, ["no grasp"])
    (request,) = planned
    # Planned around the container, without the fallback that leaves it out.
    assert request.motion_policy.dynamic_obstacle_fallback is False
    screened = request.skill_options
    assert screened.max_screened_labels == 40
    above, place, later = screened.downstream_object_target_poses
    assert above.world_displacement.ravel().tolist() == pytest.approx([0, -0.1, 0.05])
    assert place.world_displacement.ravel().tolist() == pytest.approx([0, -0.1, 0])
    assert later.world_displacement is None
    probe, reason = _run_release._release_probe(
        SimpleNamespace(engine=Engine()),
        Invocation(replace(options, screen_downstream_approach=False)),
        None,
        placement,
        labels=40,
    )
    assert probe is None and "does not screen" in reason


def test_release_selection_failure_says_which_object_no_height_reaches(
    tmp_path: Path,
) -> None:
    """A release selection run in its own process fails with its reason.

    An object no listed height can be planned to is named with its container;
    any other failure points to the selection log.
    """
    from embodichain.gen_sim._run_release import _check_release_selection

    deployment = tmp_path / "task.yaml"
    log = tmp_path / "release_selection.log"
    listed = tmp_path / "release_heights.json"
    placement = {"object": "can", "container": "basket", "heights": [0.0, 0.151]}
    listed.write_text(
        json.dumps({"placements": [{**placement, "release_height": 0.06}]})
    )
    _check_release_selection(deployment, 0, log)
    with pytest.raises(RuntimeError, match="release_selection.log"):
        _check_release_selection(deployment, 1, log)
    listed.write_text(
        json.dumps(
            {
                "screened_labels": 40,
                "release_clearance": 0.02,
                "placements": [{**placement, "release_height": None}],
            }
        )
    )
    with pytest.raises(
        ValueError,
        match="'can' among its first 40 .*'basket'.* 2 to 17 cm above its floor",
    ):
        _check_release_selection(deployment, 1, log)


def test_lowered_drawer_placement_keeps_an_earlier_turn(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lay a standing bar flat, then put it in the opened drawer: it stays flat."""
    from scipy.spatial.transform import Rotation

    from .test_articulated_parts import _write_drawer_cabinet

    _, integration, _ = _bind_authoring_plan(
        run_cfg,
        monkeypatch,
        {
            "cabinet": ("object", None),
            "drawer": ("object", "cabinet"),
            "bar": ("object", None),
            "table": ("surface", None),
        },
        [
            ("grasp", ["drawer"], {"effects": [{"kind": "held", "arms": ["auto"]}]}),
            (
                "articulate",
                ["drawer"],
                {
                    "effects": [
                        _effect(
                            "articulated", "drawer", mechanism="slide", value="open"
                        )
                    ]
                },
            ),
            ("pick", ["bar"], {}),
            (
                "orient",
                ["bar"],
                {"effects": [_effect("orientation", "bar", value="flat")]},
            ),
            (
                "place",
                ["bar"],
                {
                    "effects": [
                        _effect(
                            "relation", "bar", references=["drawer"], value="inside"
                        )
                    ]
                },
            ),
        ],
        {"cabinet": "cabinet", "bar": "bar_native", "table": "table"},
        scene_objects=(
            *_SCENE_OBJECTS[:1],
            ("bar_native", [0.04, 0.15, 0.04], [0.40, -0.12, 0.395], "dynamic"),
        ),
        articulations=(("cabinet", _write_drawer_cabinet, [0.45, 0.15, 0.32]),),
    )

    (lowerer,) = [
        item
        for item in integration["runtime_services"]["registered_semantic_lowerers"]
        if item["kind"] == "move_held_object"
    ]
    (route,) = lowerer["routes"]
    turned = Rotation.from_quat(route["pose"]["quaternion_xyzw"]).as_matrix()
    assert abs(turned[2, 2]) < 0.05
    (link,) = integration["scene_binding"]["links"]
    (container,) = link["affordances"]
    target = np.asarray(container["object_target_pose"]).reshape(4, 4)
    # The level cabinet and drawer only turn about the vertical, so the bar's
    # axes keep their height components in the drawer frame: it stays flat.
    assert target[2, :3] == pytest.approx(turned[2], abs=1e-6)


def test_closest_landing_keeps_clear_of_earlier_landings(tmp_path: Path) -> None:
    """Two cubes set down over a strip narrower than either do not overlap."""
    from embodichain.gen_sim._run_binding import _placement

    _write_scene(
        tmp_path,
        (
            *_SCENE_OBJECTS[:1],
            ("strip", [0.03, 0.01, 0.2], [0.45, 0.0, 0.325], "static"),
            ("cube_a", [0.04, 0.04, 0.04], [0.40, -0.12, 0.34], "dynamic"),
            ("cube_b", [0.04, 0.04, 0.04], [0.40, 0.12, 0.34], "dynamic"),
        ),
    )
    export = tmp_path / "scene_export"
    entries = {
        entry["uid"]: entry
        for entry in json.loads((export / "scene_config.json").read_text())[
            "rigid_object"
        ]
    }
    occupied: list[tuple[float, float, float]] = []
    notes: list[str] = []

    first, _ = _placement(
        entries["cube_a"], entries["strip"], export, occupied, closest_landing=notes
    )
    second, _ = _placement(
        entries["cube_b"], entries["strip"], export, occupied, closest_landing=notes
    )

    (a_x, a_y, a_radius), (b_x, b_y, b_radius) = occupied
    # The first cube lands over the strip centre; the second keeps both
    # footprint radii from it along the strip instead of landing on it.
    assert (first[3], first[7]) == pytest.approx((0.0, 0.0), abs=1e-6)
    assert math.hypot(b_x - a_x, b_y - a_y) >= a_radius + b_radius - 1e-6
    assert len(notes) == 2


def test_region_landing_is_chosen_inside_the_region(tmp_path: Path) -> None:
    """A second cube for the left strip lands beside the first, not past it.

    The table spans world Y in [-0.3, 0.3]; the region keeps Y <= -0.1. The
    first cube lands at (0.45, -0.14). The free point nearest the preferred
    (0.45, -0.12) lies across the region boundary, but free space remains
    inside the region.
    """
    from shapely.geometry import box

    from embodichain.gen_sim._run_binding import _placement

    _write_scene(
        tmp_path,
        (
            *_SCENE_OBJECTS[:1],
            ("cube_a", [0.04, 0.04, 0.04], [0.40, -0.12, 0.34], "dynamic"),
            ("cube_b", [0.04, 0.04, 0.04], [0.40, 0.12, 0.34], "dynamic"),
        ),
    )
    export = tmp_path / "scene_export"
    scene = json.loads((export / "scene_config.json").read_text())
    entries = {
        entry["uid"]: entry for entry in (*scene["background"], *scene["rigid_object"])
    }
    region = box(0.15, -0.3, 0.75, -0.1)
    occupied: list[tuple[float, float, float]] = []
    for uid, preferred in (("cube_a", (0.45, -0.14)), ("cube_b", (0.45, -0.12))):
        _placement(
            entries[uid],
            entries["table"],
            export,
            occupied,
            preferred_xy=preferred,
            region=region,
        )

    (a_x, a_y, a_radius), (b_x, b_y, b_radius) = occupied
    # Landings are in the table frame, centred at (0.45, 0).
    assert (a_x + 0.45, a_y) == pytest.approx((0.45, -0.14), abs=1e-6)
    assert b_y <= -0.1 + 1e-6
    assert math.hypot(b_x - a_x, b_y - a_y) >= a_radius + b_radius


def test_closest_landing_without_room_overlaps_earlier_landings_least(
    tmp_path: Path,
) -> None:
    """A second cube over a coaster smaller than one cube lands at its edge."""
    from embodichain.gen_sim._run_binding import _placement

    _write_scene(
        tmp_path,
        (
            *_SCENE_OBJECTS[:1],
            ("coaster", [0.03, 0.01, 0.03], [0.45, 0.0, 0.325], "static"),
            ("cube_a", [0.04, 0.04, 0.04], [0.40, -0.12, 0.34], "dynamic"),
            ("cube_b", [0.04, 0.04, 0.04], [0.40, 0.12, 0.34], "dynamic"),
        ),
    )
    export = tmp_path / "scene_export"
    entries = {
        entry["uid"]: entry
        for entry in json.loads((export / "scene_config.json").read_text())[
            "rigid_object"
        ]
    }
    occupied: list[tuple[float, float, float]] = []
    notes: list[str] = []

    for uid in ("cube_a", "cube_b"):
        _placement(
            entries[uid], entries["coaster"], export, occupied, closest_landing=notes
        )

    (a_x, a_y, _), (b_x, b_y, _) = occupied
    # No point over the 3 cm coaster keeps both cubes apart: the second lands
    # at a corner, as far from the first as the coaster allows, and says so.
    assert math.hypot(b_x - a_x, b_y - a_y) == pytest.approx(
        0.015 * math.sqrt(2), abs=1e-3
    )
    assert "overlaps earlier landings least" in notes[1]
    assert "overlaps" not in notes[0]


def test_pour_target_stays_inside_a_round_opening(tmp_path: Path) -> None:
    """A robot off the bowl's diagonal does not move the pour past its rim."""
    from embodichain.gen_sim._articulated_parts import _entry_pose
    from embodichain.gen_sim._run_binding import _pour_target

    export = tmp_path / "scene_export"
    export.mkdir()
    bowl = trimesh.creation.cylinder(radius=0.2, height=0.1, sections=64)
    # Scene meshes are Y-up: stand the cylinder axis along Y.
    bowl.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    bowl.export(export / "bowl.glb")
    trimesh.creation.box([0.04, 0.06, 0.04]).export(export / "cup.glb")

    def entry(uid: str, position: list[float]) -> dict:
        return dict(
            uid=uid,
            shape={"shape_type": "Mesh", "fpath": uid + ".glb"},
            init_pos=position,
            init_rot=[0, 0, 0],
            body_scale=[1, 1, 1],
        )

    receiver = entry("bowl", [0.5, 0.0, 0.35])
    target = _pour_target(
        entry("cup", [0.4, -0.12, 0.35]), receiver, "bowl", export, near=[1.5, 1.0]
    )

    mouth = 0.02 * math.sqrt(2)
    assert target["mouth_radius"] == pytest.approx(mouth, rel=1e-3)
    assert target["receiver_radius"] == pytest.approx(1.5 * mouth, rel=1e-3)
    pose = _entry_pose(receiver) @ np.asarray(target["receiver_mouth_pose"]).reshape(
        4, 4
    )
    offset = pose[:2, 3] - np.array([0.5, 0.0])
    # The pour circle stays inside the rim, toward the robot side.
    assert np.linalg.norm(offset) + target["receiver_radius"] <= 0.2 + 1e-3
    assert offset[0] > 0 and offset[1] > 0


def test_lowered_return_of_the_arms_parks_both_arms(
    run_cfg: _RunCfg, monkeypatch: pytest.MonkeyPatch
) -> None:
    _dual_runtime(run_cfg)
    left = {"arms": ["left"]}
    program, integration, report = _bind_authoring_plan(
        run_cfg,
        monkeypatch,
        {"cube": ("object", None), "table": ("surface", None)},
        [
            ("pick", ["cube"], left),
            (
                "place",
                ["cube"],
                {
                    **left,
                    "effects": [
                        _effect("relation", "cube", references=["table"], value="on")
                    ],
                },
            ),
            ("return_arms", [], {"arms": ["left", "right"]}),
        ],
        {"cube": "cube_native", "table": "table"},
        resources={"left": "left", "right": "right"},
    )

    calls = [item["steps"]["call"] for item in program["program"]["items"]]
    parks = [call for call in calls if call.get("call_id") == "simulation.park"]
    assert [call["resources"] for call in parks] == [
        {"primary": "left"},
        {"primary": "right"},
    ]
    lowerers = integration["runtime_services"]["registered_semantic_lowerers"]
    assert {"kind": "park"} in lowerers
    # The parked posture belongs to the embodiment; parking has no monitor.
    assert "simulation.park" in integration["profile"]["action_options"]
    assert "simulation.park" not in integration["profile"]["effect_monitors"]
    assert report["steps"][2]["status"] == "approximated"


@pytest.mark.parametrize("mode", ["off", "arm_roots", "configured"])
def test_handover_pose_defaults_to_the_arm_root_midpoint_only_on_request(
    run_cfg, monkeypatch, mode
):
    from embodichain.gen_sim import _handover_pose
    from embodichain.gen_sim.workflow import plan_image_task, load_task_plan
    from embodichain.gen_sim._run_binding import _bind_deployment, _load_runtime

    _dual_runtime(run_cfg)
    seen = []

    def roots(simulation, profile, resources):
        seen.append(list(resources))
        return np.array([[0.5, 0.3, 0.6], [0.5, -0.3, 0.8]])

    monkeypatch.setattr(_handover_pose, "_arm_root_positions", roots)
    semantic = dict(
        object="source",
        reference="table",
        relation="on",
        intent={"relation": "on", "terminal_behavior": "place"},
    )
    proposed = dict(
        nodes=[
            dict(
                id="pick",
                step_id="step_01",
                call=dict(kind="pick", object="source", resources={"primary": "right"}),
                depends_on=[],
                semantic=semantic,
            ),
            dict(
                id="transfer",
                step_id="step_01",
                call=dict(
                    kind="hand_over",
                    object="source",
                    resources={"source": "right", "destination": "left"},
                ),
                depends_on=["pick"],
                semantic=semantic,
            ),
            dict(
                id="place",
                step_id="step_01",
                call=dict(
                    kind="place",
                    object="source",
                    on="table_surface",
                    resources={"primary": "left"},
                ),
                depends_on=["transfer"],
                semantic=semantic,
            ),
        ],
        requirements=[
            dict(
                id="r1",
                quote=run_cfg.instruction,
                node_ids=["pick", "transfer", "place"],
            )
        ],
    )
    configured = dict(
        kind="configured_pose",
        final_position=[0.4, 0.0, 0.9],
        final_quaternion_xyzw=[0.0, 0.0, 0.0, 1.0],
    )
    binding = {
        "off": {},
        "arm_roots": {"handover_pose": "arm_root_midpoint"},
        "configured": {
            "handover_pose": "arm_root_midpoint",
            "profile": {
                "grounding_providers": {
                    "hand_over": "simulation.configured_handover_pose"
                }
            },
            "runtime_services": {"handover_pose_providers": [configured]},
        },
    }[mode]
    run_cfg = _RunCfg(**{**run_cfg.to_dict(), "binding": binding})
    run_cfg.output.mkdir()
    step = _step(
        task_type="E4",
        transfer_arm="right_arm",
        receive_arm="left_arm",
        terminal_behavior="place",
    )
    with _services(step=step, plan=proposed) as services:
        task = plan_image_task(
            run_cfg.image,
            run_cfg.instruction,
            run_cfg.output / "task",
            services=services,
        )
        scene = run_cfg.output / "scene"
        _write_scene(scene)
        from embodichain.gen_sim.services import compat

        monkeypatch.setattr(
            compat,
            "structured_call",
            lambda **kw: dict(
                objects={"source": "cube_native", "table": "table"},
                resources={"left": "left", "right": "right"},
            ),
        )
        runtime, policy, profile = _load_runtime(run_cfg)

        path = _bind_deployment(
            run_cfg,
            scene,
            task,
            runtime,
            policy,
            profile,
            services=services,
            expected_plan_digest=load_task_plan(task)["plan_digest"],
        )
    integration = yaml.safe_load((path.parent / "integration.yaml").read_text())
    if mode == "off":
        # Without the request, the deployment keeps no hand-over pose.
        assert "grounding_providers" not in integration["profile"]
        assert "handover_pose_providers" not in integration["runtime_services"]
        assert not seen
        return
    assert integration["profile"]["grounding_providers"] == {
        "hand_over": "simulation.configured_handover_pose"
    }
    providers = integration["runtime_services"]["handover_pose_providers"]
    if mode == "configured":
        assert providers == [configured] and not seen
    else:
        assert seen == [["left", "right"]]
        assert providers == [
            dict(
                kind="configured_pose",
                final_position=[0.5, 0.0, 0.7],
                final_quaternion_xyzw=[0.0, 0.0, 0.0, 1.0],
            )
        ]


@pytest.mark.parametrize(
    ("init_rot", "expected"),
    [
        # Yawed 90 degrees: base +x maps to world +y, +y to world -x.
        ([0.0, 0.0, 90.0], [[0.7, 0.2, 0.6], [1.3, 0.2, 0.6]]),
        # Turned about two axes, where extrinsic and intrinsic readings differ:
        # read as intrinsic X-Y-Z, base +x maps to world +z, +y to world -x and
        # +z to world -y.
        ([90.0, 0.0, 90.0], [[0.7, -0.5, 0.3], [1.3, -0.5, 0.3]]),
    ],
)
def test_arm_root_positions_follow_fixed_joints_from_the_robot_base(
    tmp_path, init_rot, expected
):
    from copy import deepcopy

    from embodichain.gen_sim._handover_pose import _arm_root_positions
    from embodichain.lab.sim.cfg import RobotCfg
    from embodichain.lab.sim.spawn.descriptors import _pose_from_cfg

    def fixed(name, parent, child, xyz):
        return (
            f'<joint name="{name}" type="fixed"><parent link="{parent}"/>'
            f'<child link="{child}"/><origin xyz="{xyz}" rpy="0 0 0"/></joint>'
        )

    urdf = tmp_path / "dual.urdf"
    urdf.write_text(
        '<robot name="dual">'
        + "".join(
            f'<link name="{name}"/>'
            for name in ("base", "stand", "left_root", "right_root", "left_tip")
        )
        + fixed("stand", "base", "stand", "0 0 0.5")
        + fixed("left_mount", "stand", "left_root", "0.2 0.3 0")
        + fixed("right_mount", "stand", "right_root", "0.2 -0.3 0")
        + '<joint name="left_joint" type="revolute"><parent link="left_root"/>'
        '<child link="left_tip"/><axis xyz="0 0 1"/>'
        '<limit lower="-1" upper="1" effort="1" velocity="1"/></joint>'
        "</robot>"
    )
    solver = dict(class_type="PytorchSolver", end_link_name="left_tip")
    simulation = dict(
        fpath=str(urdf),
        init_pos=[1.0, 0.0, 0.1],
        init_rot=init_rot,
        solver_cfg={
            "left_arm": dict(solver, root_link_name="left_root"),
            "right_arm": dict(solver, root_link_name="right_root"),
            "moving_arm": dict(solver, root_link_name="left_tip"),
        },
    )
    profile = dict(
        resources=[
            dict(
                resource_id=resource,
                endpoints=[dict(endpoint_id="motion", control_part=f"{resource}_arm")],
            )
            for resource in ("left", "right", "moving")
        ]
    )
    np.testing.assert_allclose(
        _arm_root_positions(simulation, profile, ["left", "right"]),
        expected,
        atol=1e-9,
    )
    # The simulator spawns the robot base at this pose: the left root, 0.5 m
    # up the stand and 0.2 m, 0.3 m along base x and y, lands where expected.
    base = _pose_from_cfg(RobotCfg.from_dict(deepcopy(simulation)))
    np.testing.assert_allclose(
        base[:3, :3] @ [0.2, 0.3, 0.5] + base[:3, 3], expected[0], atol=1e-6
    )
    with pytest.raises(ValueError, match="rigidly attached"):
        _arm_root_positions(simulation, profile, ["moving"])


def test_provider_timeout_preserves_recoverable_job(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from embodichain.gen_sim import _workflow
    from embodichain.gen_sim.scene_providers import SceneJobRef, SceneJobStatus

    job = SceneJobRef("external", "job-1", "a" * 64)
    provider = SimpleNamespace(inspect=lambda ref: SceneJobStatus(ref, "running"))
    ticks = iter((5.0, 7.0))
    monkeypatch.setattr(
        _workflow, "time", SimpleNamespace(monotonic=lambda: next(ticks))
    )
    with pytest.raises(TimeoutError, match="job-1"):
        _workflow._wait_for_scene_job(provider, job, tmp_path, 1)
    assert json.loads((tmp_path / "scene_job_ref.json").read_text()) == job.to_dict()
    assert json.loads((tmp_path / "scene_job.json").read_text())["status"] == "running"


def test_freed_arm_parks_before_the_other_arm_acts() -> None:
    from embodichain.gen_sim._run_binding import _insert_idle_arm_parks
    from embodichain.lab.task_program.language.semantic_contracts import (
        semantic_planning_catalog,
    )

    def node(node_id, call, depends_on=()):
        return dict(id=node_id, call=call, depends_on=list(depends_on))

    pick = dict(kind="pick", object="cube", resources={"primary": "left"})
    place = dict(kind="place", object="cube", on="pad", resources={"primary": "left"})
    graph = {
        "nodes": [
            node("pick_green", pick),
            node("place_green", place, ["pick_green"]),
            node(
                "pick_red", {**pick, "resources": {"primary": "right"}}, ["place_green"]
            ),
            node("pick_blue", pick, ["pick_red"]),
        ],
        "task_groups": [{"id": "step", "node_ids": ["pick_green", "place_green"]}],
    }

    parks = _insert_idle_arm_parks(graph, semantic_planning_catalog()["calls"], {})

    # Only the left arm freed by its placement parks; holding arms never do.
    assert [park["call"]["resources"] for park in parks] == [{"primary": "left"}]
    assert [item["id"] for item in graph["nodes"]] == [
        "pick_green",
        "place_green",
        "place_green__park",
        "pick_red",
        "pick_blue",
    ]
    assert graph["nodes"][3]["depends_on"] == ["place_green", "place_green__park"]
    assert graph["task_groups"][0]["node_ids"][-1] == "place_green__park"


def test_freed_default_arm_parks_before_the_other_arm_acts() -> None:
    """A call bound to no arm runs with its skill's default arm."""
    from embodichain.gen_sim._run_binding import _insert_idle_arm_parks
    from embodichain.lab.task_program.language.semantic_contracts import (
        semantic_planning_catalog,
    )

    catalog = semantic_planning_catalog()["calls"]
    defaults = {
        catalog["pick"]["skill"]: {"primary": "left"},
        catalog["place"]["skill"]: {"primary": "left"},
    }
    graph = {
        "nodes": [
            dict(id="pick_green", call=dict(kind="pick", object="cube")),
            dict(
                id="place_green",
                call=dict(kind="place", object="cube", on="pad"),
                depends_on=["pick_green"],
            ),
            dict(
                id="pick_red",
                call=dict(kind="pick", object="cube", resources={"primary": "right"}),
                depends_on=["place_green"],
            ),
            dict(
                id="place_red",
                call=dict(
                    kind="place",
                    object="cube",
                    on="pad",
                    resources={"primary": "right"},
                ),
                depends_on=["pick_red"],
            ),
            dict(
                id="pick_blue",
                call=dict(kind="pick", object="cube"),
                depends_on=["place_red"],
            ),
        ],
    }

    parks = _insert_idle_arm_parks(graph, catalog, defaults)

    # The default left arm parks before the right arm acts, and the right arm
    # parks before the default left arm acts again.
    assert [park["call"]["resources"] for park in parks] == [
        {"primary": "left"},
        {"primary": "right"},
    ]
    assert [item["id"] for item in graph["nodes"]] == [
        "pick_green",
        "place_green",
        "place_green__park",
        "pick_red",
        "place_red",
        "place_red__park",
        "pick_blue",
    ]


@pytest.mark.parametrize("park_idle_arms", [False, True])
def test_idle_arm_parking_is_bound_only_on_request(
    run_cfg, monkeypatch, park_idle_arms
):
    from embodichain.gen_sim.workflow import plan_image_task, load_task_plan
    from embodichain.gen_sim._run_binding import _bind_deployment, _load_runtime

    _dual_runtime(run_cfg)
    semantic = dict(
        object="source",
        reference="table",
        relation="on",
        intent={"relation": "on", "terminal_behavior": "place"},
    )
    proposed = dict(
        nodes=[
            dict(
                id="pick",
                step_id="step_01",
                call=dict(kind="pick", object="source", resources={"primary": "right"}),
                depends_on=[],
                semantic=semantic,
            ),
            dict(
                id="transfer",
                step_id="step_01",
                call=dict(
                    kind="hand_over",
                    object="source",
                    resources={"source": "right", "destination": "left"},
                ),
                depends_on=["pick"],
                semantic=semantic,
            ),
            dict(
                id="place",
                step_id="step_01",
                call=dict(
                    kind="place",
                    object="source",
                    on="table_surface",
                    resources={"primary": "left"},
                ),
                depends_on=["transfer"],
                semantic=semantic,
            ),
        ],
        requirements=[
            dict(
                id="r1",
                quote=run_cfg.instruction,
                node_ids=["pick", "transfer", "place"],
            )
        ],
    )
    run_cfg.binding = {**run_cfg.binding, "park_idle_arms": park_idle_arms}
    run_cfg.output.mkdir()
    step = _step(
        task_type="E4",
        transfer_arm="right_arm",
        receive_arm="left_arm",
        terminal_behavior="place",
    )
    with _services(step=step, plan=proposed) as services:
        task = plan_image_task(
            run_cfg.image,
            run_cfg.instruction,
            run_cfg.output / "task",
            services=services,
        )
        scene = run_cfg.output / "scene"
        _write_scene(scene)
        from embodichain.gen_sim.services import compat

        monkeypatch.setattr(
            compat,
            "structured_call",
            lambda **kw: dict(
                objects={"source": "cube_native", "table": "table"},
                resources={"left": "left", "right": "right"},
            ),
        )
        runtime, policy, profile = _load_runtime(run_cfg)
        path = _bind_deployment(
            run_cfg,
            scene,
            task,
            runtime,
            policy,
            profile,
            services=services,
            expected_plan_digest=load_task_plan(task)["plan_digest"],
        )
    program = json.loads((path.parent / "program.json").read_text())
    integration = yaml.safe_load((path.parent / "integration.yaml").read_text())
    segments = [item["name"] for item in program["program"]["items"]]
    lowerers = integration["runtime_services"].get("registered_semantic_lowerers", [])
    if not park_idle_arms:
        assert segments == ["pick", "transfer", "place"]
        assert {"kind": "park"} not in lowerers
        return
    # The right arm is free after the hand-over and parks before the left places.
    assert segments == ["pick", "transfer", "transfer__park", "place"]
    park = program["program"]["items"][2]["steps"]["call"]
    assert park["call_id"] == "simulation.park"
    assert park["resources"] == {"primary": "right"}
    assert {"kind": "park"} in lowerers


@pytest.mark.parametrize("collision_world", [False, True])
def test_collision_world_declares_the_table_and_unused_objects_on_request(
    run_cfg, monkeypatch, collision_world
):
    from embodichain.gen_sim.scene_engine.pipeline import generate
    from embodichain.gen_sim import _run_execution

    def scene_with_a_bystander(image, output, **kwargs):
        _write_scene(output)
        export = output / "scene_export"
        trimesh.creation.box([0.04, 0.04, 0.04]).export(export / "bystander.glb")
        path = export / "scene_config.json"
        data = json.loads(path.read_text())
        bystander = dict(data["rigid_object"][0], uid="bystander", name="bystander")
        bystander["shape"] = {"shape_type": "Mesh", "fpath": "bystander.glb"}
        bystander["init_pos"] = [0.55, 0.15, 0.34]
        data["rigid_object"].append(bystander)
        path.write_text(json.dumps(data))

    monkeypatch.setattr(generate, "generate_scene_from_image", scene_with_a_bystander)
    monkeypatch.setattr(
        _run_execution,
        "_execute_deployment",
        lambda path, **kwargs: {
            "status": "succeeded",
            "completed": True,
            "all_success": True,
            "effect_assurance": "verified",
        },
    )
    run_cfg.binding = {**run_cfg.binding, "collision_world": collision_world}
    with _services() as services:
        _run(run_cfg, services=services)
    integration = yaml.safe_load(
        (run_cfg.output / "deployment" / "integration.yaml").read_text()
    )
    roles = {
        item["simulation_uid"]: item.get("collision_role", "none")
        for item in integration["scene_binding"]["rigid_objects"]
    }
    if collision_world:
        # The grasped cube stays out of the planner world; the rest are obstacles.
        assert roles == {
            "cube_native": "none",
            "table": "static",
            "bystander": "static",
        }
    else:
        assert roles == {"cube_native": "none", "table": "none"}


def test_planned_park_is_bound_without_run_configuration(run_cfg, monkeypatch):
    from embodichain.gen_sim.workflow import plan_image_task, load_task_plan
    from embodichain.gen_sim._run_binding import _bind_deployment, _load_runtime

    _dual_runtime(run_cfg)
    place, park = "Put the cube on the table", "Return the left arm to its pose."
    run_cfg.instruction = f"{place}. {park}"
    semantic = dict(
        object="source", reference="table", relation="on", intent={"relation": "on"}
    )
    proposed = dict(
        nodes=[
            dict(
                id="pick",
                step_id="step_01",
                call=dict(kind="pick", object="source", resources={"primary": "left"}),
                depends_on=[],
                semantic=semantic,
            ),
            dict(
                id="place",
                step_id="step_01",
                call=dict(
                    kind="place",
                    object="source",
                    on="table_surface",
                    resources={"primary": "left"},
                ),
                depends_on=["pick"],
                semantic=semantic,
            ),
            dict(
                id="away",
                step_id="step_01",
                call=dict(
                    kind="registered",
                    call_id="simulation.park",
                    arguments={},
                    resources={"primary": "left"},
                ),
                depends_on=["place"],
                # A terminal park names only its arm, as the planner requires.
                semantic=dict(
                    object="terminal_park_left",
                    reference=None,
                    relation=None,
                    intent={},
                ),
            ),
        ],
        requirements=[
            dict(id="r1", quote=place, node_ids=["pick", "place"]),
            dict(id="r2", quote=park, node_ids=["away"]),
        ],
    )
    run_cfg.output.mkdir()
    step = _step(required_arm="left_arm")
    with _services(
        step=step,
        plan=proposed,
        terminal_park=[dict(arm="left", quote=park)],
    ) as services:
        task = plan_image_task(
            run_cfg.image,
            run_cfg.instruction,
            run_cfg.output / "task",
            services=services,
        )
        scene = run_cfg.output / "scene"
        _write_scene(scene)
        from embodichain.gen_sim.services import compat

        monkeypatch.setattr(
            compat,
            "structured_call",
            lambda **kw: dict(
                objects={"source": "cube_native", "table": "table"},
                resources={"left": "left"},
            ),
        )
        runtime, policy, profile = _load_runtime(run_cfg)
        path = _bind_deployment(
            run_cfg,
            scene,
            task,
            runtime,
            policy,
            profile,
            services=services,
            expected_plan_digest=load_task_plan(task)["plan_digest"],
        )
    integration = yaml.safe_load((path.parent / "integration.yaml").read_text())
    lowerers = integration["runtime_services"]["registered_semantic_lowerers"]
    # The planned park is bound although the run configures no park lowerer.
    assert {"kind": "park"} in lowerers


def test_only_side_placement_references_become_fixed_obstacles() -> None:
    from embodichain.gen_sim._run_binding import _beside_only_references

    def place(obj, reference, relation):
        return {
            "call": {
                "kind": "registered",
                "call_id": "simulation.place_relative",
                "arguments": {
                    "object": obj,
                    "reference": reference,
                    "relation": relation,
                },
            }
        }

    graph = {
        "nodes": [
            {"call": {"kind": "pick", "object": "can"}},
            place("can", "pot", "right_of"),
            place("can", "plate", "on"),
            place("cup", "bowl", "left_of"),
            {"call": {"kind": "pick", "object": "bowl"}},
        ]
    }

    # The pot is only beside; the plate supports, the bowl is also grasped.
    assert _beside_only_references(graph, {"can", "pot", "plate", "cup", "bowl"}) == {
        "pot"
    }
