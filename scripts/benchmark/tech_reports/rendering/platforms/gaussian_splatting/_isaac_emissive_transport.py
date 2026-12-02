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
"""Untimed native HDR controls for emissive-mesh illumination of Garden splats."""

from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import itertools
import subprocess
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ...experiments.gaussian_splatting._gaussian_compare_common import (
    load_camera_viewports,
    viewport_camera_matrices,
)
from ...experiments.gaussian_splatting._gaussian_relighting_scene import mesh_states

__all__ = ["verify_emissive_transport"]


def _receiver_mask(rig: dict[str, Any], args: Any, frame: int) -> np.ndarray:
    """Select grass below the emitter, excluding conservative bounds of all props."""
    views, intrinsics = viewport_camera_matrices(
        load_camera_viewports(args.camera_file, 1), args.width, args.height
    )
    excluded = np.zeros((args.height, args.width), dtype=bool)
    sphere = None
    for prop in mesh_states(rig, frame):
        extent = prop["size"] * (1.0 if prop["shape"] == "sphere" else 0.5)
        corners = np.asarray(list(itertools.product((-extent, extent), repeat=3)))
        points = np.column_stack((corners, np.ones(8))) @ np.asarray(prop["pose"]).T
        camera = points @ views[0].T
        if np.any(camera[:, 2] <= 0):
            raise RuntimeError("emissive audit props cross the camera near plane")
        projected = camera[:, :3] @ intrinsics[0].T
        pixels = projected[:, :2] / projected[:, 2:3]
        lower = np.floor(pixels.min(axis=0)).astype(int) - 4
        upper = np.ceil(pixels.max(axis=0)).astype(int) + 4
        x0, y0 = np.maximum(lower, (0, 0))
        x1, y1 = np.minimum(upper, (args.width, args.height))
        excluded[y0:y1, x0:x1] = True
        if prop["name"] == "amber_emissive_sphere":
            sphere = (x0, y0, x1, y1)
    if sphere is None:
        raise RuntimeError("emissive audit requires the amber sphere")
    x0, _, x1, y1 = sphere
    pad = max(8, (x1 - x0) // 2)
    selected = np.zeros_like(excluded)
    selected[
        min(args.height, y1 + 3) : min(args.height, y1 + pad + 12),
        max(0, x0 - pad) : min(args.width, x1 + pad),
    ] = True
    selected &= ~excluded
    if selected.sum() < 100:
        raise RuntimeError(
            "insufficient unobstructed Gaussian grass for emission audit"
        )
    return selected


def _render_control(args: Any) -> None:
    """Render one control from initial scene authoring in an isolated process."""
    from ...experiments.gaussian_splatting._gaussian_compare_common import (
        load_gaussian_ply,
    )
    from ...experiments.gaussian_splatting._gaussian_comparison_modes import (
        load_relighting_rig,
    )
    from isaacsim_gaussian_benchmark import (
        _author_field,
        _author_cameras,
        _author_mesh_props,
        _author_relighting,
        _configure_renderer,
        _configure_render_product,
        _srgb_rgb8,
    )

    rig = load_relighting_rig(args.relighting_rig)
    rig["gaussian_ambient"] = 0.0
    for light in rig["lights"]:
        light["intensity"] = 0.0
    if args.state == "off":
        for prop in rig["mesh_props"]:
            prop["material"]["emission_intensity"] = 0.0
    rig["mesh_animation"]["start_seconds"] += (
        args.frame_index / rig["mesh_animation"]["fps"]
    )
    ply = load_gaussian_ply(args.ply)
    from isaacsim import SimulationApp

    package = Path(importlib.metadata.distribution("isaacsim").locate_file("isaacsim"))
    extensions = [
        value
        for name in ("exts", "extscache", "apps")
        for value in ("--ext-folder", str(package / name))
    ]
    app = SimulationApp(
        {
            "headless": True,
            "hide_ui": True,
            "disable_viewport_updates": True,
            "multi_gpu": False,
            "active_gpu": args.gpu_id,
            "renderer": "RealTimePathTracing",
            "width": args.width,
            "height": args.height,
            "create_new_stage": False,
            "extra_args": [
                "--/app/extensions/registryEnabled=false",
                "--/rtx-transient/aov/enableRtxAovs=true",
                "--/rtx-transient/aov/enableRtxAovsSecondary=true",
                *extensions,
            ],
        },
        experience=str(args.experience),
    )
    exit_code = 1
    try:
        import carb.settings
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Sdf

        _configure_renderer(args.max_bounces)
        context = omni.usd.get_context()
        context.new_stage()
        stage = context.get_stage()
        _author_field(stage, ply)
        del ply
        _author_relighting(stage, rig, args.relighting_mdl)
        ops = _author_mesh_props(stage, rig)
        camera = _author_cameras(stage, args)
        product = rep.create.render_product_tiled(
            cameras=camera,
            tile_resolution=(args.width, args.height),
            force_new=True,
            name="EmissiveControl",
        )
        _configure_render_product(stage, product, args.max_bounces)
        settings = carb.settings.get_settings()
        prim = stage.GetPrimAtPath(product.path)
        for name in (
            "rtpt:cached:enabled",
            "rtpt:lightcache:cached:enabled",
            "post:lensFlares:enabled",
        ):
            prim.CreateAttribute("omni:rtx:" + name, Sdf.ValueTypeNames.Bool).Set(False)
            settings.set("/rtx/" + name.replace(":", "/"), False)
        annotators = [
            rep.AnnotatorRegistry.get_annotator(name, device=f"cuda:{args.gpu_id}")
            for name in ("HdrColor", "LdrColor")
        ]
        for annotator in annotators:
            annotator.attach(product)
        step = {"rt_subframes": 1, "delta_time": 0.0, "pause_timeline": True}
        if "wait_for_render" in inspect.signature(rep.orchestrator.step).parameters:
            step["wait_for_render"] = True
        for _ in range(32):
            rep.orchestrator.step(**step)
        hdr = np.asarray(annotators[0].get_data(device="cpu", do_array_copy=True))
        rgb = _srgb_rgb8(
            np.asarray(annotators[1].get_data(device="cpu", do_array_copy=True))
        )
        if hdr.shape != (args.height, args.width, 4) or not np.isfinite(hdr).all():
            raise RuntimeError("invalid isolated native HDR capture")
        actual = np.asarray([np.asarray(op.Get()).T for op in ops])
        expected = np.asarray([prop["pose"] for prop in mesh_states(rig, 0)])
        np.testing.assert_allclose(actual, expected, atol=1e-5)
        args.output.mkdir(parents=True, exist_ok=True)
        np.save(args.output / "hdr.npy", hdr[..., :3], allow_pickle=False)
        np.save(args.output / "rgb.npy", rgb[None], allow_pickle=False)
        Image.fromarray(rgb).save(args.output / "capture.png")
        (args.output / "result.json").write_text(
            json.dumps(
                {
                    "status": "ok",
                    "state": args.state,
                    "hdr": str((args.output / "hdr.npy").resolve()),
                    "capture_output": str((args.output / "rgb.npy").resolve()),
                    "sample_output": str((args.output / "capture.png").resolve()),
                    "initial_point_intensities": [
                        light["intensity"] for light in rig["lights"]
                    ],
                    "initial_ambient": rig["gaussian_ambient"],
                    "initial_emission_intensities": sorted(
                        {
                            prop["material"].get("emission_intensity", 0)
                            for prop in rig["mesh_props"]
                        }
                    ),
                    "frozen_mesh_frame": args.frame_index,
                },
                indent=2,
            )
            + "\n"
        )
        exit_code = 0
    finally:
        app.close(exit_code=exit_code)


def verify_emissive_transport(
    args: Any, *, frame_index: int, repeat: int, max_bounces: int | None = None
) -> dict[str, Any]:
    """Compare two fresh native renderer sessions, excluding all mesh projections."""
    from ...experiments.gaussian_splatting._gaussian_comparison_modes import (
        load_relighting_rig,
    )

    output = args.output_dir / "emissive_transport" / f"isaacsim_c1_r{repeat}"
    output.mkdir(parents=True, exist_ok=True)
    rig = load_relighting_rig(args.relighting_rig)
    bounces = args.max_bounces if max_bounces is None else max_bounces
    selected = _receiver_mask(rig, args, frame_index)
    Image.fromarray(selected.astype(np.uint8) * 255).save(output / "receiver_mask.png")
    controls = {}
    for state in ("off", "on"):
        target = output / state
        command = [
            str(args.isaac_python),
            "-m",
            f"{__package__}._isaac_emissive_transport",
            "--state",
            state,
            "--output",
            str(target),
            "--ply",
            str(args.ply),
            "--relighting-rig",
            str(args.relighting_rig),
            "--relighting-mdl",
            str(args.isaac_relighting_mdl),
            "--camera-file",
            str(args.camera_file),
            "--experience",
            str(args.isaac_experience),
            "--width",
            str(args.width),
            "--height",
            str(args.height),
            "--gpu-id",
            str(args.gpu_id),
            "--frame-index",
            str(frame_index),
            "--max-bounces",
            str(bounces),
        ]
        log = output / f"{state}.log"
        print(f"IsaacSim emissive control {state}: fresh renderer", flush=True)
        with log.open("w") as stream:
            completed = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        if completed.returncode != 0:
            raise RuntimeError(f"emissive control {state} failed; see {log}")
        controls[state] = json.loads((target / "result.json").read_text())
        linear = np.load(controls[state]["hdr"], allow_pickle=False)
        controls[state]["mean_receiver_luminance"] = float(
            (linear[selected] @ [0.2126, 0.7152, 0.0722]).mean()
        )
    off = np.load(controls["off"]["hdr"], allow_pickle=False)
    on = np.load(controls["on"]["hdr"], allow_pickle=False)
    delta = (on[selected] - off[selected]) @ [0.2126, 0.7152, 0.0722]
    gain, positive = float(delta.mean()), float((delta > 0.001).mean())
    result = {
        "verified": gain > 0.002 and positive > 0.5,
        "fresh_processes": True,
        "receiver_pixels": int(selected.sum()),
        "receiver_mask": str((output / "receiver_mask.png").resolve()),
        "mean_receiver_luminance_gain": gain,
        "positive_receiver_fraction": positive,
        "controls": controls,
        "settings": {
            "point_lights": 0,
            "gaussian_ambient": 0,
            "bloom": False,
            "radiance_cache": False,
            "many_light_cache": False,
            "mesh_light_sampling": True,
            "max_bounces": bounces,
            "warmup_frames_per_control": 32,
            "frozen_mesh_frame": frame_index,
        },
        "timing_scope": "independent diagnostic processes; benchmark timings retained",
    }
    (output / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "ply",
        "relighting-rig",
        "relighting-mdl",
        "camera-file",
        "experience",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--state", choices=("off", "on"), required=True)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--frame-index", type=int, default=46)
    parser.add_argument("--max-bounces", type=int, default=8)
    options = parser.parse_args()
    options.camera_count = 1
    _render_control(options)
