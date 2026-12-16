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
"""Benchmark completed Genesis Nyx RGB camera batches on an unchanged PLY.

Run through run_gaussian_compare.py --engines genesis --genesis-python ...
Supported runtime: Genesis 1.4.x, gs-nyx-plugin 0.1.10, gs-nyx 0.1.9.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import platform
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from ...experiments.gaussian_splatting._gaussian_compare_common import (
    SCHEMA_VERSION,
    _read_ply_header,
    asset_fingerprint,
    load_camera_viewports,
    process_gpu_memory_mib,
    save_rgb_capture,
    summarize_frame_times,
    viewport_camera_matrices,
    write_result,
)


def _camera_definition(
    viewport: dict[str, Any], width: int, height: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Preserve the raw camera frame and compute vertical field of view."""
    source_width, source_height = viewport["image_resolution"]
    if not np.isclose(width / height, source_width / source_height, rtol=1.0e-6):
        raise ValueError(
            "Nyx pinhole FOV requires the viewport aspect ratio; "
            f"use {source_width}x{source_height} or an exact scaled "
            "resolution (DexShop: 640x377)."
        )
    pose = np.asarray(viewport["pose"], dtype=np.float64)
    position, forward, up = pose[:3, 3], -pose[:3, 2], pose[:3, 1]
    focal_y = source_width * viewport["lens_mm"] / viewport["sensor_width_mm"]
    return (
        position,
        position + forward,
        up,
        float(2 * np.arctan(source_height / (2 * focal_y))),
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Render every camera on each timed frame and record process VRAM."""
    if min(args.camera_count, args.width, args.height, args.measure, args.spp) <= 0:
        raise ValueError(
            "camera count, resolution, measurements and spp must be positive"
        )
    if args.warmup < 0:
        raise ValueError("warmup must not be negative")
    if args.camera_motion != "static":
        raise ValueError("Genesis viewport benchmark supports static cameras only")
    viewports = load_camera_viewports(args.camera_file, args.camera_count)
    definitions = [_camera_definition(v, args.width, args.height) for v in viewports]

    import torch
    import genesis as gs
    import gs_nyx.nyx_py_renderer as npr
    import gs_nyx.nyx_py_sdk as nps
    from gs_nyx_plugin.nyx_camera_options import NyxCameraOptions

    if not torch.cuda.is_available():
        raise RuntimeError("Genesis Nyx requires a supported NVIDIA GPU and driver")
    torch.cuda.set_device(args.gpu_id)
    device = torch.device("cuda", args.gpu_id)
    # Nyx uses its native Vulkan/driver backend. Torch's CUDA compilation
    # version does not establish whether this native renderer can run.
    gs.init(backend=gs.gpu, logging_level="warning")
    field = nps.LightFieldAsset()
    field.type = nps.ELightFieldType.GaussianField
    field.uri = str(args.ply.expanduser().absolute())
    field.position = nps.float3(0.0, 0.0, 0.0)
    field.rotation = nps.quaternion(0.0, 0.0, 0.0, 1.0)
    scene = gs.Scene(sim_options=gs.options.SimOptions(dt=0.01), show_viewer=False)

    with tempfile.TemporaryDirectory(prefix="3dgs-nyx-camera-") as folder:
        from PIL import Image

        # With no environment Nyx uses a gray fallback behind translucent
        # splats. An explicit black map matches gsplat's zero background.
        background_path = Path(folder) / "black_environment.png"
        Image.new("RGB", (4, 2), (0, 0, 0)).save(background_path)
        environment = nps.EnvironmentMapAsset()
        environment.texture = str(background_path)
        environment.layout = nps.EEnvMapLayout.LongLat
        environment.multiplier = 1.0
        cameras = []
        for index, (viewport, definition) in enumerate(zip(viewports, definitions)):
            position, lookat, up, fov_y = definition
            profile = nps.CameraProfileAsset()
            profile.set_fov_y(fov_y)
            profile.colorManagement.toneMapper = nps.EToneMapper.Off
            profile_path = Path(folder) / f"camera_{index:02d}.json"
            nps.export_camera_profile_file(str(profile_path), profile)
            cameras.append(
                scene.add_sensor(
                    NyxCameraOptions(
                        res=(args.width, args.height),
                        # The Genesis API owns native Nyx coordinate
                        # conversion. Pass the unchanged PLY-world pose.
                        pos=tuple(map(float, position)),
                        lookat=tuple(map(float, lookat)),
                        up=tuple(map(float, up)),
                        camera_profile=str(profile_path),
                        near=viewport["clip_start"],
                        far=viewport["clip_end"],
                        spp=args.spp,
                        denoise=False,
                        render_mode=getattr(npr.ERenderMode, args.render_mode),
                        anti_aliasing=nps.EAntiAliasing.Off,
                        # The exporter concatenates fields from all sensors. Register
                        # this shared field once, instead of duplicating it C times.
                        light_fields=[field] if index == 0 else [],
                        env_maps=[environment] if index == 0 else [],
                        open_window=False,
                    )
                )
            )
        process_memory_before = process_gpu_memory_mib(args.gpu_id)
        build_started = time.perf_counter()
        scene.build(n_envs=1)
        if torch.cuda.current_device() != args.gpu_id:
            raise RuntimeError(
                "Nyx selected a different GPU; isolate the requested GPU with "
                "CUDA_VISIBLE_DEVICES and pass --gpu-id 0"
            )
        torch.cuda.synchronize(device)
        build_ms = (time.perf_counter() - build_started) * 1000
        process_memory_after_load = process_gpu_memory_mib(args.gpu_id)

        def render_batch() -> list[Any]:
            # read() lazily renders all shared cameras. Timing step() alone
            # would measure simulation while leaving blank/cached RGB images.
            scene.step()
            return [camera.read().rgb for camera in cameras]

        first_started = time.perf_counter()
        images = render_batch()
        torch.cuda.synchronize(device)
        first_frame_ms = (time.perf_counter() - first_started) * 1000
        for _ in range(args.warmup):
            images = render_batch()
        torch.cuda.synchronize(device)
        process_memory_after_warmup = process_gpu_memory_mib(args.gpu_id)
        frame_ms = []
        for _ in range(args.measure):
            torch.cuda.synchronize(device)
            started = time.perf_counter_ns()
            images = render_batch()
            torch.cuda.synchronize(device)
            frame_ms.append((time.perf_counter_ns() - started) / 1.0e6)
        process_memory_after_measure = process_gpu_memory_mib(args.gpu_id)
        rgb = np.stack([image[0].cpu().numpy() for image in images])
        capture_output = save_rgb_capture(args.capture_output, rgb)
        sample_output = None
        if args.sample_output is not None:
            from PIL import Image

            sample_output = str(args.sample_output.expanduser().resolve())
            Path(sample_output).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.ascontiguousarray(rgb[0])).save(sample_output)
        _, gaussian_count, vertex_dtype = _read_ply_header(args.ply)
        rest_count = sum(
            name.startswith("f_rest_") for name in vertex_dtype.names or ()
        )
        sh_degree = int(round(np.sqrt(rest_count / 3 + 1) - 1))
        metrics = summarize_frame_times(
            frame_ms,
            camera_count=args.camera_count,
            width=args.width,
            height=args.height,
            gaussian_count=gaussian_count,
        )
        metrics.update(
            output_mean_rgba8=float(rgb.mean()),
            output_nonzero_fraction=float(np.count_nonzero(rgb) / rgb.size),
        )
        views, intrinsics = viewport_camera_matrices(viewports, args.width, args.height)
        result = {
            "schema": SCHEMA_VERSION,
            "status": "ok",
            "engine": "genesis-nyx",
            "engine_version": importlib.metadata.version("genesis-world"),
            "comparison_tier": "native-rgb",
            "timing_boundary": "scene.step plus all camera.read calls; synchronized CUDA completion",
            "batch_rendering": "native Nyx render_batch, one shared Gaussian field",
            "asset": asset_fingerprint(args.ply),
            "gaussian_count": gaussian_count,
            "sh_degree": sh_degree,
            "asset_transform": "identity",
            "camera_file": str(args.camera_file.resolve()),
            "camera_file_sha256": asset_fingerprint(args.camera_file)["sha256"],
            "view_matrices": views.tolist(),
            "intrinsics": intrinsics.tolist(),
            "camera_count": args.camera_count,
            "resolution": [args.width, args.height],
            "camera_motion": args.camera_motion,
            "aovs": ["color"],
            "warmup_frames": args.warmup,
            "measure_frames": args.measure,
            "spp": args.spp,
            "render_mode": args.render_mode,
            "tone_mapper": "Off",
            "anti_aliasing": "Off",
            "background_rgb": [0.0, 0.0, 0.0],
            "background_source": "generated constant-black environment map",
            "build_ms": build_ms,
            "first_frame_ms": first_frame_ms,
            "process_memory_before_mib": process_memory_before,
            "process_memory_after_load_mib": process_memory_after_load,
            "process_memory_after_warmup_mib": process_memory_after_warmup,
            "process_memory_after_measure_mib": process_memory_after_measure,
            "sample_output": sample_output,
            "capture_output": capture_output,
            "frame_times_ms": frame_ms,
            "metrics": metrics,
            "runtime": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "cuda_runtime": torch.version.cuda,
                "gs_nyx": importlib.metadata.version("gs-nyx"),
                "gs_nyx_plugin": importlib.metadata.version("gs-nyx-plugin"),
                "gpu": torch.cuda.get_device_name(args.gpu_id),
                "gpu_id": args.gpu_id,
                "pid": os.getpid(),
            },
        }
        gs.destroy()
        return result


def build_parser() -> argparse.ArgumentParser:
    """Build the common worker CLI plus native Nyx quality controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ply", type=Path, required=True)
    parser.add_argument("--camera-count", type=int, required=True)
    parser.add_argument("--camera-file", type=Path, required=True)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=377)
    parser.add_argument("--fx", type=float, default=600.0)
    parser.add_argument("--fy", type=float, default=600.0)
    parser.add_argument("--warmup", type=int, default=64)
    parser.add_argument("--measure", type=int, default=100)
    parser.add_argument("--spp", type=int, default=1)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument(
        "--camera-motion", choices=("static", "orbit"), default="static"
    )
    parser.add_argument(
        "--render-mode", choices=("Forward", "FastPathTracer"), default="Forward"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sample-output", type=Path)
    parser.add_argument("--capture-output", type=Path)
    return parser


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    write_result(arguments.output, run(arguments))
