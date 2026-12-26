# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Run a self-contained tray collision repair through the Blender provider."""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import trimesh
import yaml

from embodichain.gen_sim._run_config import _load_run_config
from embodichain.gen_sim._workflow import _run
from embodichain.gen_sim.services import ChatResponse, GenSimServices, GenSimServicesCfg
from embodichain_blender.provider import BlenderProvider

__all__: list[str] = []


def _prepare(root: Path, resources: Path) -> None:
    root.mkdir(parents=True, exist_ok=False)
    Image.new("RGB", (100, 80), "white").save(root / "source.png")
    # Closed, shallow dish with an 8 mm high rim. A single convex hull
    # fills the interior even though a centered cube is within pose tolerance.
    tray = trimesh.creation.revolve(
        [[0, -0.008], [0.14, -0.008], [0.14, 0.008], [0.13, 0.008], [0.13, 0], [0, 0]],
        sections=48,
    )
    tray.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    sources = {}
    objects = []
    for uid, mesh, pos in [
        ("table", trimesh.creation.box([0.6, 0.04, 1.0]), [0.60, 0, 0.73]),
        ("cube_native", trimesh.creation.box([0.04] * 3), [0.45, 0.02, 0.771]),
        ("tray", tray, [0.6, 0.18, 0.758]),
    ]:
        sources[uid] = uid + ".glb"
        mesh.export(root / sources[uid])
        item = dict(
            uid=uid, source=uid, members=["geometry_0"], position_m=pos, body="static"
        )
        if uid == "cube_native":
            item.update(body="dynamic", mass_kg=0.05, category="cube")
        if uid == "tray":
            item["collision"] = "convex_hull"
        objects.append(item)
    (root / "recipe.yaml").write_text(
        yaml.safe_dump(dict(sources=sources, objects=objects))
    )
    profile = dict(recipe=str(root / "recipe.yaml"), jobs_root=str(root / "jobs"))
    provider = BlenderProvider(profile)
    matrix = np.diag([1.0, -1.0, -1.0, 1.0])
    matrix[2, 3] = 0.007
    config = dict(
        schema_version="embodichain.gensim-run/v1",
        image="source.png",
        instruction="Put the cube on the tray",
        output="run",
        runtime=str(resources / "runtime.yaml"),
        execution_policy="embodichain/extensions/tasks/configs/components/execution_policies/motion_gen_verified.yaml",
        scene_provider=dict(
            id="blender", profile=profile, options=provider.pinned_options()
        ),
        binding=dict(
            profile=dict(
                action_options=dict(
                    pick=dict(
                        kind="pick_up", fixed_object_to_eef=matrix.flatten().tolist()
                    )
                )
            )
        ),
        feedback=dict(max_attempts=2, support_gap_m=0.004),
    )
    (root / "run.yaml").write_text(yaml.safe_dump(config))


class _Scripted:
    def __init__(self, rows: list[dict]) -> None:
        self.rows = deque(rows)

    def complete(self, request: Any) -> ChatResponse:
        return ChatResponse(text=json.dumps(self.rows.popleft()))


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    resources = Path(__file__).resolve().parents[1] / "scripted_pick_place"
    root = args.output.resolve()
    _prepare(root, resources)
    messages = json.loads(
        (resources / "responses.json").read_text().replace("table", "tray")
    )
    messages["task_interpretation"] *= 2
    messages["task_image_grounding"].append(messages["task_image_grounding"][-1])
    with GenSimServices(
        GenSimServicesCfg(), injected={k: _Scripted(v) for k, v in messages.items()}
    ) as services:
        result = _run(
            _load_run_config(argparse.Namespace(config=root / "run.yaml")),
            services=services,
        )
    for row in result["attempts"]:
        print(row["path"], row["issue"], row["detail"])
    raise SystemExit(int(result["status"] != "succeeded"))


if __name__ == "__main__":
    _main()
