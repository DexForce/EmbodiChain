# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Worker lifecycle, recipe pinning and real Blender/USD delivery."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time

import pytest
import yaml

from embodichain.gen_sim.scene_providers import SceneGenerationRequest
from embodichain_blender import provider
from embodichain_blender._recipe import digest
from embodichain_blender._worker import _execute


def _case(
    root: Path, **settings
) -> tuple[provider.BlenderProvider, SceneGenerationRequest]:
    import trimesh

    trimesh.creation.box([0.1, 0.2, 0.3]).export(root / "scene.glb")
    (root / "recipe.yaml").write_text(
        yaml.safe_dump(
            {
                "sources": {"main": "scene.glb"},
                "objects": [
                    dict(
                        uid="target",
                        source="main",
                        members=["geometry_0"],
                        body="static",
                        collision="convex_hull",
                        position_m=[1.0, 2.0, 3.0],
                    )
                ],
            }
        )
    )
    adapter = provider.BlenderProvider(
        dict(jobs_root=str(root / "jobs"), recipe=str(root / "recipe.yaml"), **settings)
    )
    image = root / "image.png"
    image.write_bytes(b"test")
    req = root / "requirements.json"
    req.write_text("{}")
    return adapter, SceneGenerationRequest(
        "test",
        image,
        digest(image),
        req,
        digest(req),
        root / "out",
        adapter.pinned_options(),
    )


def test_reconnect_cancel_and_source_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, request = _case(tmp_path)
    started = []
    monkeypatch.setattr(provider, "_start", started.append)
    ref = adapter.submit(request, idempotency_key="a")
    assert adapter.submit(request, idempotency_key="a") == ref
    assert len(started) == 1
    assert adapter.inspect(ref).status == "unknown"
    adapter.resume(ref)
    assert len(started) == 2
    with pytest.raises(ValueError, match="mismatch"):
        adapter.submit(replace(request, task_id="other"), idempotency_key="a")
    adapter.cancel(ref)
    _execute(started[0])
    assert adapter.inspect(ref).status == "cancelled"
    with pytest.raises(ValueError, match="not ready"):
        adapter.materialize(ref, tmp_path / "cancelled")
    (tmp_path / "scene.glb").write_bytes(b"changed")
    with pytest.raises(ValueError, match="pins"):
        adapter.submit(request, idempotency_key="b")


def test_reject_duplicate_selection_and_escaping_source(tmp_path: Path) -> None:
    adapter, _ = _case(tmp_path)
    recipe = tmp_path / "recipe.yaml"
    doc = yaml.safe_load(recipe.read_text())
    doc["objects"].append(dict(doc["objects"][0], uid="duplicate"))
    recipe.write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError, match="ownership"):
        adapter.pinned_options()
    doc["objects"].pop()
    doc["sources"]["main"] = "../scene.glb"
    recipe.write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError, match="relative"):
        adapter.pinned_options()


@pytest.mark.skipif(
    not os.getenv("EMBODICHAIN_BLENDER_EXECUTABLE"), reason="requires Blender"
)
def test_generator_publication_repair_and_tamper(tmp_path: Path) -> None:
    from embodichain.gen_sim.workflow import load_generated_scene
    from dexsim.kit.simready import parse_ready_usd
    from pxr import Usd, UsdGeom

    script = tmp_path / "adapter.py"
    script.write_text("""
import json, os, sys, shutil
from pathlib import Path
assert sys.argv[1]=="--job" and "SOLVER_API_KEY" not in os.environ
job=json.loads(Path(sys.argv[2]).read_text())
assert job["stage"]=="sample" and job["input"]["backend"]=="blender"
root=Path(__file__).parent
(root/"once").touch(exist_ok=False)
artifact=Path(job["output_dir"])/"artifact"
artifact.mkdir()
shutil.copyfile(root/"scene.glb",artifact/"scene.glb")
Path(job["result_file"]).write_text(json.dumps({"artifact":str(artifact),"model":"fixture"}))
""")
    adapter, req = _case(
        tmp_path, command=[sys.executable, str(script)], generator_revision="fixture"
    )

    def run(request: SceneGenerationRequest, key: str) -> Path:
        ref = adapter.submit(request, idempotency_key=key)
        stop = time.monotonic() + 90
        while (status := adapter.inspect(ref)).status in {
            "queued",
            "running",
        } and time.monotonic() < stop:
            time.sleep(0.1)
        assert status.status == "succeeded", status
        return adapter.materialize(ref, tmp_path / key)

    first = run(req, "first")
    scene = load_generated_scene(first)
    patch = {
        "operation": "set_static_collision",
        "uid": "target",
        "expected": "convex_hull",
        "value": "triangle_mesh",
    }
    opts = dict(
        req.options,
        parent_candidate_id=scene["scene_id"],
        feedback_sha256="a" * 64,
        attempt_id="2",
        corrections=[patch],
    )
    second = run(replace(req, options=opts), "second").rename(tmp_path / "relocated")
    assert load_generated_scene(second)["parent_candidate_id"] == scene["scene_id"]
    usd = second / "scene.usdz"
    stage = Usd.Stage.Open(str(usd))
    assert list(
        UsdGeom.Xformable(stage.GetPrimAtPath("/Scene/target"))
        .GetLocalTransformation()
        .ExtractTranslation()
    ) == [1, 2, 3]
    for path, approx in [(first, "convexHull"), (second, "none")]:
        (body,) = parse_ready_usd(path / "scene.usdz").mesh_objects
        assert body.collisions[0].approximation.value == approx
    (second / "meshes/target.glb").write_bytes(b"tamper")
    with pytest.raises(ValueError):
        load_generated_scene(second)
