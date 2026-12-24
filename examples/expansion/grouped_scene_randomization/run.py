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

"""Download demo assets, generate, reload and preview scene layouts.

Run from the repository root with ``embodichain run-example
expansion/grouped_scene_randomization/run --render --preview``.
Use ``--source`` for another portable export. See the adjacent README.
"""

from __future__ import annotations

import argparse
from itertools import combinations
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from embodichain.lab.scripts._layout_preview import render_layouts, snapshot_export
from embodichain.gen_sim.scene_engine.randomization.adapter import (
    randomize_scene_export,
)
from embodichain.gen_sim.scene_engine.randomization.baseline import (
    prepare_scene_baseline,
)

from embodichain.gen_sim.scene_engine.randomization.cfg import (
    SceneRandomizationCfg,
    load_randomization_config,
)
from embodichain.gen_sim.scene_engine.randomization.generation import randomize_scene
from embodichain.gen_sim.scene_engine.randomization.loading import (
    LoadedLayouts,
    load_layouts,
    preview_layouts,
)
from embodichain.gen_sim.scene_engine.randomization.persistence import save_layouts


def _verify(
    loaded: LoadedLayouts, baseline: dict[str, Any], targets: tuple[str, ...] = ()
) -> dict[str, Any]:
    """Independently measure mesh bounds and preserve every unselected edge."""
    from embodichain.gen_sim.scene_engine.pipeline.utils.scene_generation_utils import (
        load_glb_mesh,
    )

    export = loaded.output_root / "scene_export"
    config = json.loads((export / "scene_config.json").read_text())
    entries = config["background"] + config["rigid_object"]
    vertices = {}
    for entry in entries:
        mesh = load_glb_mesh(export / entry["shape"]["fpath"])
        points = np.asarray(mesh.vertices) * entry.get("body_scale", [1, 1, 1])
        vertices[entry["uid"]] = points[:, [0, 2, 1]] * [1, -1, 1]
    parents = {
        m["entity_id"]: m["parent_id"] for g in baseline["groups"] for m in g["members"]
    }
    table = baseline["table"]
    center, half = np.array(table["center_xy"]), np.array(table["size_xy"]) / 2
    max_error, min_gap, min_edge = 0.0, math.inf, math.inf
    changes_by_uid = {uid: [] for uid in targets}
    for variant in loaded.variants:
        poses = {
            **loaded.baseline_poses,
            **{c.entity_uid: np.array(c.arena_pose) for c in variant.pose_changes},
        }
        boxes = []
        for group in baseline["groups"]:
            members = [group["root_id"], *(m["entity_id"] for m in group["members"])]
            points = np.concatenate(
                [
                    vertices[uid] @ poses[uid][:3, :3].T + poses[uid][:3, 3]
                    for uid in members
                ]
            )[:, :2]
            minimum, maximum = points.min(0), points.max(0)
            boxes.append(((minimum + maximum) / 2, (maximum - minimum) / 2))
            min_edge = min(
                min_edge,
                float(np.min(minimum - (center - half))),
                float(np.min(center + half - maximum)),
            )
        for uid, parent in parents.items():
            relative = np.linalg.inv(poses[parent]) @ poses[uid]
            original = (
                np.linalg.inv(loaded.baseline_poses[parent])
                @ loaded.baseline_poses[uid]
            )
            if uid not in targets:
                max_error = max(max_error, float(np.max(np.abs(relative - original))))
            else:
                changes_by_uid[uid].append(
                    float(np.linalg.norm(relative[:2, 3] - original[:2, 3]))
                )
        for (a, ah), (b, bh) in combinations(boxes, 2):
            min_gap = min(min_gap, float(np.max(np.abs(a - b) - ah - bh)))
    if max_error > 1e-9 or min_edge < -1e-7:
        raise RuntimeError(
            "Saved layouts failed fixed parent-relative pose or table-bound checks."
        )
    return {
        "layout_count": len(loaded.variants),
        "group_count": len(baseline["groups"]),
        "entity_count": len(loaded.baseline_poses),
        "max_fixed_parent_pose_error": max_error,
        "min_table_edge_clearance_m": min_edge,
        "min_group_aabb_axis_clearance_m": min_gap,
        "member_xy_displacement_range_m": {
            uid: [min(values), max(values)] for uid, values in changes_by_uid.items()
        },
        "physics_steps": 0,
    }


def main() -> None:
    """Copy an export, generate a saved run, and optionally render or play it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        default="TabletopFourBases/scene_export",
        help="Registered asset reference, scene_export directory or its parent workspace.",
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("outputs/tabletop_four_bases_demo")
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("shared_scene_randomization.yaml"),
    )
    parser.add_argument(
        "--render", action="store_true", help="Save native PNG/MP4/GIF previews."
    )
    parser.add_argument(
        "--preview", action="store_true", help="Play layouts in Viser until Ctrl-C."
    )
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--layout-format", choices=("json", "packed"), default=None)
    args = parser.parse_args()
    try:
        workspace = snapshot_export(args.source, args.output_root)
    except ValueError as exc:
        parser.error(str(exc))
    raw = yaml.safe_load(args.config.read_text())
    if not isinstance(raw, dict):
        parser.error("--config must contain a policy mapping.")
    if raw.get("schema_version") == 4:
        if args.layout_format is not None:
            raw["layout_storage"] = args.layout_format
        run = randomize_scene_export(
            workspace, args.config if args.layout_format is None else raw
        )
        manifest = json.loads((run / "run_result.json").read_text())
        policy = json.loads((run / "policy.json").read_text())
        targets = tuple(policy["intra_group"]["targets"])
        margin = policy["collision_margin_m"]
        baseline = prepare_scene_baseline(
            SceneRandomizationCfg(
                scene_path=workspace / "scene_export",
                base_data_path=workspace / "scene_export/scene_randomization_base.yaml",
            )
        ).data
    else:
        cfg = load_randomization_config(args.config, output_root=workspace)
        result = randomize_scene(cfg)
        run = save_layouts(
            result, output_root=workspace, layout_format=args.layout_format or "json"
        )
        manifest = {
            "seed": cfg.seed,
            "status": result.status,
            "attempts": result.attempts,
        }
        targets = tuple(cfg.intra_group.targets) if cfg.intra_group else ()
        margin = cfg.collision_margin_m
        baseline = result.baseline.data
    loaded = load_layouts(run / "layouts")
    if not len(loaded.variants):
        raise RuntimeError(
            f"No layouts generated: {manifest['status']}; inspect {run}."
        )
    report = _verify(loaded, baseline, targets)
    report.update(**{key: manifest[key] for key in ("seed", "status", "attempts")})
    if report["min_group_aabb_axis_clearance_m"] < margin - 1e-9:
        raise RuntimeError("Saved layouts violate the configured group clearance.")
    (run / "demo_verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    print(f"Saved run: {run}", flush=True)
    if args.render:
        render_layouts(loaded, baseline, run / "preview")
        print(f"Previews: {run / 'preview'}", flush=True)
    if args.preview:
        from embodichain.lab.visualization import VisualizationCfg, ViserServerCfg

        preview_layouts(
            run / "layouts",
            interval=1.5,
            headless=True,
            visualization=VisualizationCfg(
                backend="viser",
                viser_server=ViserServerCfg(host="127.0.0.1", port=args.port),
            ),
        )


if __name__ == "__main__":
    main()
