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

"""Benchmark gsplat forward rendering on the canonical DexSim 3DGS scene."""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from ...experiments.gaussian_splatting._gaussian_compare_common import (
    SCHEMA_VERSION,
    save_rgb_capture,
    cuda_device_identity,
    asset_fingerprint,
    camera_matrices,
    load_camera_viewports,
    viewport_camera_matrices,
    load_gaussian_ply,
    process_gpu_memory_mib,
    summarize_frame_times,
    write_result,
)


def _git_commit(path: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run(args: argparse.Namespace) -> Dict[str, Any]:
    import torch
    import gsplat

    reference_only = getattr(args, "reference_only", False)
    if not torch.cuda.is_available():
        raise RuntimeError("gsplat benchmark requires a CUDA GPU")
    if args.camera_count <= 0 or args.width <= 0 or args.height <= 0:
        raise ValueError("camera count and resolution must be positive")

    torch.cuda.set_device(args.gpu_id)
    torch.cuda.empty_cache()
    if not reference_only:
        torch.cuda.reset_peak_memory_stats(args.gpu_id)
        process_memory_before = process_gpu_memory_mib(args.gpu_id)
        started = time.perf_counter()
    ply = load_gaussian_ply(args.ply)
    if not reference_only:
        cpu_load_ms = (time.perf_counter() - started) * 1000.0

    if not reference_only:
        upload_started = time.perf_counter()
    device = torch.device("cuda", args.gpu_id)
    means = torch.from_numpy(ply.means).to(device)
    quats = torch.from_numpy(ply.quats_wxyz).to(device)
    scales = torch.from_numpy(ply.scales).to(device)
    opacities = torch.from_numpy(ply.opacities).to(device)
    colors = torch.from_numpy(ply.sh_coefficients).to(device)
    torch.cuda.synchronize(device)
    if not reference_only:
        upload_ms = (time.perf_counter() - upload_started) * 1000.0
        input_allocated = torch.cuda.memory_allocated(device)
        input_reserved = torch.cuda.memory_reserved(device)
        process_memory_after_load = process_gpu_memory_mib(args.gpu_id)
        torch.cuda.reset_peak_memory_stats(device)

    static_cameras = camera_matrices(
        args.camera_count,
        args.width,
        args.height,
        raw_asset_coordinates=True,
        fx=args.fx,
        fy=args.fy,
        camera_file=args.camera_file,
    )
    static_views = torch.from_numpy(static_cameras[0]).to(device)
    static_ks = torch.from_numpy(static_cameras[1]).to(device)
    viewports = (
        load_camera_viewports(args.camera_file, args.camera_count)
        if args.camera_file
        else None
    )
    backgrounds = torch.zeros(
        (args.camera_count, 3), dtype=torch.float32, device=device
    )

    @torch.inference_mode()
    def render(frame_index: int):
        if args.camera_motion == "static":
            views, ks = static_views, static_ks
        else:
            if viewports is not None:
                viewmats, _ = viewport_camera_matrices(
                    viewports, args.width, args.height, frame_index, args.camera_motion
                )
            else:
                viewmats, _ = camera_matrices(
                    args.camera_count,
                    args.width,
                    args.height,
                    frame_index=frame_index,
                    motion=args.camera_motion,
                    raw_asset_coordinates=True,
                    fx=args.fx,
                    fy=args.fy,
                )
            views, ks = torch.from_numpy(viewmats).to(device), static_ks
        return gsplat.rasterization(
            means,
            quats,
            scales,
            opacities,
            colors,
            views,
            ks,
            args.width,
            args.height,
            sh_degree=ply.sh_degree,
            packed=args.packed,
            render_mode="RGB",
            rasterize_mode="classic",
            backgrounds=backgrounds,
            near_plane=0.01,
            far_plane=1000.0,
        )

    wall_ms = []
    cuda_ms = []
    last_meta = None
    if reference_only:
        # Compile the forward path once, then capture the exact final pose
        # requested by the participant timing workloads.
        outputs = render(0)
        torch.cuda.synchronize(device)
        del outputs
        render_colors, render_alphas, last_meta = render(args.warmup + args.measure)
        torch.cuda.synchronize(device)
    else:
        first_started = time.perf_counter()
        outputs = render(0)
        torch.cuda.synchronize(device)
        first_frame_ms = (time.perf_counter() - first_started) * 1000.0
        del outputs

        outputs = None
        for frame in range(args.warmup):
            outputs = render(frame + 1)
        torch.cuda.synchronize(device)
        del outputs
        process_memory_after_warmup = process_gpu_memory_mib(args.gpu_id)

        for frame in range(args.measure):
            torch.cuda.synchronize(device)
            event_start = torch.cuda.Event(enable_timing=True)
            event_end = torch.cuda.Event(enable_timing=True)
            started_ns = time.perf_counter_ns()
            event_start.record()
            render_colors, render_alphas, last_meta = render(args.warmup + frame + 1)
            event_end.record()
            event_end.synchronize()
            wall_ms.append((time.perf_counter_ns() - started_ns) / 1.0e6)
            cuda_ms.append(float(event_start.elapsed_time(event_end)))

    capture = render_colors.detach().clamp(0, 1).mul(255).to(torch.uint8).cpu().numpy()
    capture_output = save_rgb_capture(
        args.capture_output, np.ascontiguousarray(capture)
    )
    if not reference_only:
        assert last_meta is not None
        projected = (
            int(last_meta["radii"].shape[0])
            if args.packed
            else int((last_meta["radii"] > 0).sum().item())
        )
        intersections = int(last_meta["isect_ids"].numel())
        image_mean = float(render_colors.mean().item())
        alpha_mean = float(render_alphas.mean().item())
        peak_allocated = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)
        process_memory_after_measure = process_gpu_memory_mib(args.gpu_id)
    sample_output = None
    if args.sample_output is not None:
        from PIL import Image

        sample_output = str(args.sample_output.resolve())
        args.sample_output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.ascontiguousarray(capture[0])).save(args.sample_output)

    metrics = {}
    if not reference_only:
        metrics = summarize_frame_times(
            wall_ms,
            camera_count=args.camera_count,
            width=args.width,
            height=args.height,
            gaussian_count=ply.vertex_count,
            single_camera_mean_ms=args.single_camera_mean_ms,
        )
        metrics.update(
            {
                "cuda_mean_ms": float(np.mean(cuda_ms)),
                "cuda_p95_ms": float(np.percentile(cuda_ms, 95)),
                "cpu_submit_overhead_mean_ms": float(
                    np.mean(np.asarray(wall_ms) - np.asarray(cuda_ms))
                ),
                "projected_splats": projected,
                "tile_intersections": intersections,
                "projected_fraction": projected
                / float(ply.vertex_count * args.camera_count),
                "intersections_per_projected_splat": intersections
                / float(max(1, projected)),
                "projected_splats_per_second": projected * 1000.0 / metrics["mean_ms"],
                "tile_intersections_per_second": intersections
                * 1000.0
                / metrics["mean_ms"],
                "image_mean": image_mean,
                "alpha_mean": alpha_mean,
            }
        )
    gsplat_root = Path(gsplat.__file__).resolve().parents[1]
    result = {
        "schema": SCHEMA_VERSION,
        "status": "ok",
        "engine": "gsplat",
        "comparison_tier": "pure-raster",
        "reference_only": reference_only,
        "engine_version": getattr(gsplat, "__version__", None),
        "module_path": str(Path(gsplat.__file__).resolve()),
        "camera_file": (
            asset_fingerprint(args.camera_file) if args.camera_file else None
        ),
        "capture_output": capture_output,
        "gpu": cuda_device_identity(args.gpu_id),
        "engine_commit": _git_commit(gsplat_root),
        "asset": asset_fingerprint(args.ply),
        "gaussian_count": ply.vertex_count,
        "sh_degree": ply.sh_degree,
        "camera_count": args.camera_count,
        "resolution": [args.width, args.height],
        "fx_fy": [float(static_cameras[1][0, 0, 0]), float(static_cameras[1][0, 1, 1])],
        "intrinsics_per_view": static_cameras[1].tolist(),
        "synthetic_fx_fy": [args.fx, args.fy],
        "camera_motion": args.camera_motion,
        "aovs": ["color", "alpha"],
        "packed": args.packed,
        "warmup_frames": args.warmup,
        "measure_frames": args.measure,
        "sample_output": sample_output,
        "metrics": metrics,
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(args.gpu_id),
            "gpu_id": args.gpu_id,
            "pid": os.getpid(),
        },
    }
    if reference_only:
        result.update(
            {
                "final_frame_index": args.warmup + args.measure,
                "rendered_frames": 2,
            }
        )
    else:
        result.update(
            {
                "timing_boundary": "Python call plus synchronized CUDA completion",
                "frame_times_ms": wall_ms,
                "cpu_load_ms": cpu_load_ms,
                "gpu_upload_ms": upload_ms,
                "first_frame_ms": first_frame_ms,
                "input_allocated_mib": input_allocated / (1024.0 * 1024.0),
                "input_reserved_mib": input_reserved / (1024.0 * 1024.0),
                "peak_allocated_mib": peak_allocated / (1024.0 * 1024.0),
                "peak_reserved_mib": peak_reserved / (1024.0 * 1024.0),
                "transient_allocated_mib": (peak_allocated - input_allocated)
                / (1024.0 * 1024.0),
                "process_memory_before_mib": process_memory_before,
                "process_memory_after_load_mib": process_memory_after_load,
                "process_memory_after_warmup_mib": process_memory_after_warmup,
                "process_memory_after_measure_mib": process_memory_after_measure,
            }
        )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ply", type=Path, required=True)
    parser.add_argument("--camera-count", type=int, required=True)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fx", type=float, default=600.0)
    parser.add_argument("--fy", type=float, default=600.0)
    parser.add_argument("--warmup", type=int, default=64)
    parser.add_argument("--measure", type=int, default=100)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument(
        "--reference-only",
        action="store_true",
        help="Render only the final quality-reference pose; omit performance measurement.",
    )
    parser.add_argument(
        "--camera-motion", choices=("static", "orbit", "dolly"), default="static"
    )
    parser.add_argument("--camera-file", type=Path)
    parser.add_argument("--packed", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--single-camera-mean-ms", type=float, default=0.0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sample-output", type=Path)
    parser.add_argument("--capture-output", type=Path)
    return parser


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    write_result(arguments.output, run(arguments))
