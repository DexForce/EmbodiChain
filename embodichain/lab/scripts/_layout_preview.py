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

"""Preview a saved batch of grouped scene layouts in a disposable workspace."""

from __future__ import annotations

import math
from pathlib import Path
import shutil
import subprocess
from typing import Any
import numpy as np

from embodichain.data import get_data_path
from embodichain.gen_sim.scene_engine.randomization.loading import LoadedLayouts


def snapshot_export(source_ref: str, output_root: Path) -> Path:
    """Copy the original export without writing derived geometry into the asset cache."""
    source = Path(source_ref).expanduser()
    registered = not source.exists() and not source.is_absolute()
    if registered:
        source = Path(get_data_path(source_ref))
    source = source.resolve()
    workspace = output_root.expanduser().resolve()
    if source == workspace or source in workspace.parents:
        raise ValueError(
            "Choose an output workspace outside the source asset directory."
        )
    if registered:
        cache_root = source.parent if source.name == "scene_export" else source
        if workspace == cache_root or cache_root in workspace.parents:
            raise ValueError(
                "Choose an output workspace outside the downloaded asset cache."
            )
    export = (
        source if (source / "scene_config.json").is_file() else source / "scene_export"
    )
    if not (export / "scene_config.json").is_file():
        raise ValueError("--source must select a scene_export directory or its parent.")
    if workspace.exists():
        if any(workspace.iterdir()):
            raise ValueError(
                "--output-root must be empty; use a new directory for each demo."
            )
    workspace.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        export,
        workspace / "scene_export",
        ignore=shutil.ignore_patterns(
            "scene_randomization_base.yaml", "scene_randomization_geometry"
        ),
    )
    return workspace


def render_layouts(
    loaded: LoadedLayouts, baseline: dict[str, Any], output: Path
) -> None:
    """Render every saved layout with one native scene and one fixed camera."""
    from PIL import Image, ImageDraw, ImageFont

    from embodichain.gen_sim.scene_engine.pipeline.utils.scene_usd import (
        load_scene_export_into_sim,
    )
    from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
    from embodichain.lab.sim.scene import SceneChangeSet, SceneView, apply_changes
    from embodichain.lab.sim.scene.expansion import apply_scene_variants
    from embodichain.lab.sim.sensors import CameraCfg
    from embodichain.lab.visualization import VisualizationCfg

    width, height = 960, 640
    table = baseline["table"]
    span = max(table["size_xy"])
    target = np.array([*table["center_xy"], table["surface_z"] + 0.1 * span])
    eye = target + span * np.array([0.62, -0.96, 1.52])
    focal = height / (2 * math.tan(math.radians(45) / 2))
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            device="cpu",
            width=width,
            height=height,
            visualization=VisualizationCfg(backend="none"),
        )
    )
    images = []
    try:
        load_scene_export_into_sim(
            sim=sim, output_root=loaded.output_root, force_static_rigids=True
        )
        camera = sim.add_sensor(
            sensor_cfg=CameraCfg(
                uid="layout_preview",
                width=width,
                height=height,
                intrinsics=(focal, focal, width / 2, height / 2),
                extrinsics=CameraCfg.ExtrinsicsCfg(
                    eye=tuple(eye), target=tuple(target), up=(0.0, 0.0, 1.0)
                ),
            )
        )
        sim.prepare()
        view = SceneView(sim)
        all_poses = [loaded.baseline_poses] + [
            {change.entity_uid: change.arena_pose for change in variant.pose_changes}
            for variant in loaded.variants
        ]
        for index, poses in enumerate(all_poses):
            if index == 0:
                apply_changes(view, SceneChangeSet(poses, tuple(poses)))
            else:
                variant = loaded.variants[index - 1]
                apply_scene_variants(
                    sim,
                    [variant],
                    env_ids=[0],
                    movable_entity_ids=tuple(
                        change.entity_uid for change in variant.pose_changes
                    ),
                )
            # Refresh the native camera after the pose publication; never step physics.
            with sim.render_frame(capture_camera_images=False):
                for _ in range(4):
                    camera.update()
            rgb = camera.get_data()["color"][0, ..., :3].cpu().numpy()
            images.append(Image.fromarray(rgb).copy())
            print(f"Rendered {index}/{len(loaded.variants)}", flush=True)
    finally:
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()

    output.mkdir(parents=True, exist_ok=True)
    frames = output / "frames"
    frames.mkdir(exist_ok=True)
    font = ImageFont.truetype("DejaVuSans.ttf", 22)
    for index, image in enumerate(images):
        image.save(output / f"layout_{index:03d}.png")
        frame = Image.new("RGB", (width * 2, height + 64), "#111827")
        frame.paste(images[0], (0, 64))
        frame.paste(image, (width, 64))
        draw = ImageDraw.Draw(frame)
        draw.text((24, 20), "ORIGINAL SCENE", font=font, fill="#e5e7eb")
        label = "ORIGINAL" if index == 0 else f"VARIANT {index:02d} / {len(images) - 1}"
        draw.text((width + 24, 20), label, font=font, fill="#67e8f9")
        frame.save(frames / f"frame_{index:03d}.png")

    selected = np.linspace(0, len(images) - 1, min(6, len(images)), dtype=int)
    sheet = Image.new("RGB", (1440, math.ceil(len(selected) / 3) * 360), "#111827")
    draw = ImageDraw.Draw(sheet)
    for cell, index in enumerate(selected):
        x, y = cell % 3 * 480, cell // 3 * 360
        sheet.paste(images[index].resize((480, 320)), (x, y + 40))
        label = "Original" if index == 0 else f"Variant {index:02d}"
        draw.text((x + 16, y + 8), label, font=font, fill="#e5e7eb")
    sheet.save(output / "contact_sheet.png")

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            "2",
            "-i",
            str(frames / "frame_%03d.png"),
            "-c:v",
            "libx264",
            "-r",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output / "comparison.mp4"),
        ],
        check=True,
    )
    # Keep the inline animation compact while retaining the full-resolution MP4.
    animation = []
    for path in sorted(frames.glob("frame_*.png")):
        with Image.open(path) as frame:
            animation.append(frame.resize((1152, 422)))
    animation[0].save(
        output / "comparison.gif",
        save_all=True,
        append_images=animation[1:],
        duration=500,
        loop=0,
    )
