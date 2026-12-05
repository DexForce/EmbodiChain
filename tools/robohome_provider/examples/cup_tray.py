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

"""Build a local cup/tray fixture, render its own RGB, and execute a GenSim pilot.

Usage: python examples/cup_tray.py OUTPUT --embodichain PATH --robohome PATH
Requires the adapter entry point installed in the active GenSim environment.
"""

from __future__ import annotations
import argparse
from collections import deque
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import trimesh
import yaml
from PIL import Image
from embodichain.gen_sim._workflow import _run
from embodichain.gen_sim._run_config import _load_run_config
from embodichain.gen_sim.scene_providers import (
    SceneGenerationRequest,
    load_scene_generation_provider,
)
from embodichain.gen_sim.services import ChatResponse, GenSimServices, GenSimServicesCfg
from embodichain_robohome.provider import digest, write_json


def fixtures(root: Path) -> Path:
    # Geometry is authored in local Z-up meters. GLB measurement assets are Y-up.
    surfaces = []

    def asset(uid, category, pos, size, color, mesh, boxes, *, mass=None):
        mesh.visual = trimesh.visual.texture.TextureVisuals(
            material=trimesh.visual.material.PBRMaterial(
                baseColorFactor=color, metallicFactor=0, roughnessFactor=0.65
            )
        )
        mesh.apply_transform(
            trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0])
        )
        f = root / (uid + ".glb")
        mesh.export(f)
        surfaces.append(
            dict(
                uid=uid,
                category=category,
                description=category,
                position_m=pos,
                size_m=size,
                contact={
                    "static_friction": 1.0,
                    "dynamic_friction": 0.7,
                    "contact_offset_m": 0.001,
                },
                mesh=f.name,
                mesh_sha256=digest(f),
                colliders=boxes,
                body_type="dynamic" if mass else "static",
                mass_kg=mass,
            )
        )

    def cuboid(center, size, yaw=0):
        return dict(center=center, half_extents=[x / 2 for x in size], yaw_rad=yaw)

    def mesh_boxes(boxes):
        parts = []
        for box in boxes:
            mesh = trimesh.creation.box(extents=np.asarray(box["half_extents"]) * 2)
            mesh.apply_transform(
                trimesh.transformations.rotation_matrix(box["yaw_rad"], [0, 0, 1])
            )
            mesh.apply_translation(box["center"])
            parts.append(mesh)
        return trimesh.util.concatenate(parts)

    table = [cuboid([0, 0, 0], [0.60, 1.0, 0.04])]
    for x in (-0.25, 0.25):
        for y in (-0.45, 0.45):
            table.append(cuboid([x, y, -0.375], [0.035, 0.035, 0.71]))
    asset(
        "worktable",
        "wooden table",
        [0.60, 0, 0.73],
        [0.6, 1, 0.75],
        [145, 97, 62, 255],
        mesh_boxes(table),
        table,
    )
    tray = [cuboid([0, 0, -0.004], [0.19, 0.16, 0.006])]
    for sign in (-1, 1):
        tray.append(cuboid([sign * 0.093, 0, 0.0025], [0.004, 0.16, 0.009]))
        tray.append(cuboid([0, sign * 0.078, 0.0025], [0.182, 0.004, 0.009]))
    asset(
        "tray",
        "tray",
        [0.60, 0.18, 0.757],
        [0.19, 0.16, 0.014],
        [76, 132, 146, 255],
        mesh_boxes(tray),
        tray,
    )
    r, h, wall = 0.022, 0.048, 0.003
    profile = [
        [0, -h / 2],
        [r, -h / 2],
        [r, h / 2],
        [r - wall, h / 2],
        [r - wall, -h / 2 + 0.004],
        [0, -h / 2 + 0.004],
    ]
    cup = trimesh.creation.revolve(profile, sections=24)
    boxes = [cuboid([0, 0, -0.022], [0.036, 0.036, 0.004])]
    for i in range(16):
        a = i * math.tau / 16
        boxes.append(
            cuboid(
                [(r - wall / 2) * math.cos(a), (r - wall / 2) * math.sin(a), 0],
                [wall, 2 * r * math.tan(math.pi / 16), h],
                a,
            )
        )
    asset(
        "cup",
        "cup",
        [0.59, -0.10, 0.775],
        [2 * r, 2 * r, h],
        [188, 66, 43, 255],
        cup,
        boxes,
        mass=0.045,
    )
    path = root / "task_assets.json"
    write_json(path, {"objects": surfaces})
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--embodichain", type=Path, required=True)
    p.add_argument("--robohome", type=Path, required=True)
    p.add_argument(
        "--sampled-grasp",
        action="store_true",
        help="Use generated grasp labels instead of the fixture-specific top-down grasp.",
    )
    args = p.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    repo = args.embodichain.resolve()
    robo = args.robohome.resolve()
    example = repo / "examples/gensim/scripted_pick_place"
    torch.set_num_threads(4)
    recipe = fixtures(root)
    profile = dict(
        checkout=str(robo),
        revision=subprocess.check_output(
            ["git", "-C", str(robo), "rev-parse", "HEAD"], text=True
        ).strip(),
        jobs_root=str(root / "jobs"),
        task_assets=str(recipe),
    )
    options = dict(
        mode="shell",
        floorplan_id="demo_1br",
        seed=42,
        task_assets_sha256=digest(recipe),
    )
    # First obtain an observation of this exact deterministic candidate.
    # This first request conditions on a hand-drawn metric plan, not a task photograph.
    from PIL import ImageDraw

    lib = json.loads(
        (robo / "src/engine/source/configs/floorplans/demo_floorplans.json").read_text()
    )
    plan = next(x for x in lib["plans"] if x["plan_id"] == "demo_1br")
    image = Image.new("RGB", (480, 480), "white")
    draw = ImageDraw.Draw(image)
    for room in plan["rooms"]:
        bounds = [20 + 48 * v for v in room["bounds_m"]]
        draw.rectangle(bounds, outline="black", width=2)
        draw.text((bounds[0] + 3, bounds[1] + 3), room["room_id"], fill="black")
    source = root / "plan.png"
    image.save(source)
    req = root / "reference_requirements.json"
    write_json(req, {"purpose": "render reference for task planning"})
    provider = load_scene_generation_provider("robohome", profile)
    request = SceneGenerationRequest(
        "reference",
        source,
        digest(source),
        req,
        digest(req),
        root / "reference-job",
        options,
    )
    job = provider.submit(request, idempotency_key=request.request_hash)
    if provider.submit(request, idempotency_key=request.request_hash) != job:
        raise RuntimeError("Scene submission was not idempotent")
    limit = time.monotonic() + 300
    while (status := provider.resume(job)).status in {
        "queued",
        "running",
    } and time.monotonic() < limit:
        time.sleep(0.5)
    if status.status != "succeeded":
        raise RuntimeError(status)
    provider.materialize(job, root / "preview/run/scene")
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("capture_scene.py")),
            str(root / "preview"),
        ],
        check=True,
    )
    instruction = "Put the cup on the tray"
    config = dict(
        schema_version="embodichain.gensim-run/v1",
        image="preview/task-view.png",
        instruction=instruction,
        output="run",
        runtime=str(example / "runtime.yaml"),
        execution_policy=str(
            repo
            / "embodichain/extensions/tasks/configs/components/execution_policies/motion_gen_verified.yaml"
        ),
        headless=True,
        prepare_grasps=True,
        task_id="cup_on_tray",
        scene_provider=dict(id="robohome", profile=profile, options=options),
    )
    if not args.sampled_grasp:
        tcp = np.diag([1.0, -1.0, -1.0, 1.0])
        tcp[2, 3] = 0.007
        config["binding"] = {
            "profile": {
                "action_options": {
                    "pick": {
                        "kind": "pick_up",
                        "fixed_object_to_eef": tcp.flatten().tolist(),
                        "hand_interp_steps": 40,
                        "grasp_settle_steps": 30,
                    },
                    "place": {
                        "kind": "place",
                        "preserve_current_object_orientation": True,
                        "hand_interp_steps": 40,
                        "release_settle_steps": 50,
                    },
                }
            }
        }
    cfg = root / "run.yaml"
    cfg.write_text(yaml.safe_dump(config))
    responses = json.loads(
        (example / "responses.json")
        .read_text()
        .replace("cube_native", "cup")
        .replace("cube", "cup")
        .replace("table", "tray")
    )
    # Use the measured native segmentation bounds for the scripted grounding.
    bounds = json.loads((root / "preview/observation.json").read_text())
    for obj in responses["task_image_grounding"][0]["objects"]:
        obj["bbox"] = bounds["cup" if obj["id"] == "source" else "tray"]

    class Scripted:
        def __init__(self, rows):
            self.rows = deque(rows)

        def complete(self, request):
            return ChatResponse(text=json.dumps(self.rows.popleft()))

    with GenSimServices(
        GenSimServicesCfg(),
        injected={
            k: Scripted(v * 2 if k == "task_interpretation" else v)
            for k, v in responses.items()
        },
    ) as services:
        result = _run(
            _load_run_config(argparse.Namespace(config=cfg)), services=services
        )
    print("Native workflow:", result["status"])
    raise SystemExit(int(result["status"] != "succeeded"))


if __name__ == "__main__":
    main()
