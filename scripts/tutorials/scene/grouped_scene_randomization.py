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

"""Change the layout policy and measure the number of moved objects per layout."""

from __future__ import annotations

import argparse
from pathlib import Path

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
    load_layouts,
    preview_layouts,
)
from embodichain.gen_sim.scene_engine.randomization.persistence import save_layouts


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
    else:
        cfg = load_randomization_config(args.config, output_root=workspace)
        result = randomize_scene(cfg)
        run = save_layouts(
            result, output_root=workspace, layout_format=args.layout_format or "json"
        )

    # Compare the recorded poses, not just the requested candidate count.
    loaded = load_layouts(run / "layouts")
    if not loaded.variants:
        raise RuntimeError(f"No feasible layouts saved under {run}")
    print(f"{len(loaded.variants)} layouts saved under {run}")
    print("Changes per layout", [len(v.pose_changes) for v in loaded.variants])
    if args.render:
        baseline = prepare_scene_baseline(
            SceneRandomizationCfg(
                scene_path=workspace / "scene_export",
                base_data_path=workspace / "scene_export/scene_randomization_base.yaml",
            )
        ).data
        render_layouts(loaded, baseline, run / "preview")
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
