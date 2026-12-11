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
"""Render University of Opole benchmark views with DexSim flat or HLOD.

This is the visual HLOD sample that backs Sheet 2 of the two-sheet benchmark.
One invocation measures one mode (flat or HLOD); run it twice to compare the
same 32 viewports:

  ./run_suite.sh --preview-only --session-dir results/suite_example

Output (default ``results/university-views/dexsim-{flat,hlod}``):
  views/view_XX_<name>.png     per-viewport captures
  contact_sheet_<mode>_32.png  labeled 8x4 grid
  summary.json                 mode, timings, FPS, VRAM, per-view stats

The script renders small camera groups for the preview/QA workload. Timed
Sheet 2 measurements come from ``run_suite.sh`` and the standard comparison
runner.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ...experiments.gaussian_splatting._gaussian_compare_common import (
    load_camera_viewports,
    process_gpu_memory_mib,
)
from .dexsim_gaussian_benchmark import _DeviceCompletionBarrier
from ._dexsim_scene_capture import (
    create_capture_scene,
    create_grouped_cameras,
    load_gaussian_instances,
    read_camera_layers,
)


def build_summary(doc: dict, frame: np.ndarray) -> dict:
    rgb = frame[..., :3].astype(np.float32)
    gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return {
        "mean": round(float(gray.mean()), 2),
        "std": round(float(gray.std()), 2),
        "nonzero_rgb": int(np.count_nonzero(frame[..., :3])),
        "minmax": [int(frame[..., :3].min()), int(frame[..., :3].max())],
    }


def contact_sheet(
    frames: list[np.ndarray],
    labels: list[str],
    width: int,
    height: int,
    *,
    mode: str,
    sidecar: str | None,
) -> Image.Image:
    columns, rows = 8, 4
    pad, label_h, title_h = 4, 20, 52
    cell_w = width + 2 * pad
    cell_h = height + label_h + 2 * pad
    sheet = Image.new("RGB", (columns * cell_w, rows * cell_h + title_h), (16, 16, 16))
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (10, 6),
        f"DexSim splatting ({mode}) - University of Opole - "
        f"32 viewports at {width}x{height}",
        fill=(240, 240, 240),
    )
    subtitle = (
        "camera_viewport_university.json, raw asset frame, no asset rotation, "
        "captured SH shading"
    )
    if sidecar:
        subtitle += f" | HLOD sidecar: {Path(sidecar).name}"
    draw.text((10, 26), subtitle, fill=(255, 230, 80))
    for index, (frame, label) in enumerate(zip(frames, labels)):
        row, column = divmod(index, columns)
        x = column * cell_w + pad
        y = title_h + row * cell_h + pad
        draw.text((x, y), label, fill=(120, 255, 120))
        sheet.paste(Image.fromarray(frame), (x, y + label_h))
    return sheet


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ply", type=Path, required=True)
    parser.add_argument("--camera-file", type=Path, required=True)
    parser.add_argument(
        "--lod-sidecar",
        type=Path,
        default=None,
        help="Prebuilt .dgslod sidecar; omit for the flat SH0 baseline",
    )
    parser.add_argument("--lod-target-px", type=float, default=0.000001)
    parser.add_argument("--lod-max-gaussians", type=int, default=1_000_000)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument(
        "--group-size",
        type=int,
        default=2,
        help="cameras per preview group",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument(
        "--profile",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="render only the first N viewports (0 = all)",
    )
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory supplied by the Bash launcher",
    )
    args = parser.parse_args()

    import dexsim
    from dexsim import spawn

    camera_file = args.camera_file.expanduser().resolve()
    ply_path = args.ply.expanduser().absolute()
    sidecar = args.lod_sidecar.expanduser().absolute() if args.lod_sidecar else None
    mode = "hlod" if sidecar is not None else "flat"
    if sidecar is not None and not sidecar.is_file():
        raise SystemExit(f"HLOD sidecar not found: {sidecar}")
    count = args.limit if args.limit > 0 else 32
    viewports = load_camera_viewports(camera_file, count)
    if args.width < 64 or args.height < 36 or args.group_size < 1:
        raise SystemExit("invalid width/height/group-size")
    output_dir = args.output_dir.expanduser().resolve()
    views_dir = output_dir / "views"
    views_dir.mkdir(parents=True, exist_ok=True)

    config = dexsim.WorldConfig()
    config.open_windows = False
    config.gpu_id = args.gpu_id
    config.renderer = dexsim.types.Renderer.OFFLINERT
    config.enable_render_profiler = False
    config.use_default_physics = False
    config.log_startup_info = False
    config.raytrace_config.spp = 1
    config.raytrace_config.render_iterations_per_frame = 1
    config.raytrace_config.jitter_primary_rays = False
    config.raytrace_config.output_srgb = False
    config.set_rt_render_modes(
        window=dexsim.types.RTRenderMode.RAW,
        offscreen=dexsim.types.RTRenderMode.RAW,
    )
    config.gaussian_config.enabled = True
    config.gaussian_config.approach = dexsim.GaussianRenderApproach.SPLATTING
    config.gaussian_config.shading_mode = dexsim.GaussianShadingMode.CAPTURED_SH
    if sidecar is not None:
        config.gaussian_config.lod_mode = dexsim.GaussianLodMode.DYNAMIC_HIERARCHY
        config.gaussian_config.lod_target_pixel_size = args.lod_target_px
        config.gaussian_config.lod_max_nodes_per_camera = args.lod_max_gaussians
    config.gaussian_config.workspace_slot_count = 1
    config.gaussian_config.workspace_memory_budget_mb = 0
    config.postprocess_config.tone_mapping_enabled = False

    def gpu_mem() -> float:
        value = process_gpu_memory_mib(args.gpu_id)
        return float(value) if value is not None else -1.0

    mem_before = gpu_mem()

    class VramPeak(threading.Thread):
        """Sample this process's NVML VRAM while rendering."""

        def __init__(self) -> None:
            super().__init__(daemon=True)
            self.peak = 0.0
            self._event = threading.Event()

        def run(self) -> None:
            while not self._event.is_set():
                value = gpu_mem()
                if value > self.peak:
                    self.peak = value
                self._event.wait(0.02)

        def stop(self) -> float:
            self._event.set()
            self.join(timeout=2.0)
            return self.peak

    print(f"Mode: {mode} | PLY: {ply_path}", flush=True)
    if sidecar is not None:
        print(f"HLOD sidecar: {sidecar}", flush=True)
    print(f"GPU process VRAM before world: {mem_before:.0f} MiB", flush=True)
    world = dexsim.World(config)
    world.set_manual_update(True)
    world.set_delta_time(1.0 / 60.0)
    world.enable_physics(False)
    scene, arenas = create_capture_scene(world)
    synchronizer = None
    vram = None
    try:
        started = time.perf_counter()
        splat = load_gaussian_instances(
            scene,
            arenas,
            ply_path,
            np.eye(4, dtype=np.float32),
            lod_path=sidecar,
        )[0]
        # benchmark contract with --camera-file: asset rotation/location identity
        splat.set_rotation_euler(0.0, 0.0, 0.0, degree=True)
        splat.set_location(0.0, 0.0, 0.0)
        load_s = time.perf_counter() - started
        source_splats = int(splat.source_splat_count)
        sh_degree = int(splat.sh_degree)
        mem_after_load = gpu_mem()
        print(
            f"loaded {source_splats} splats SH{sh_degree} in {load_s:.2f} s; "
            f"process VRAM {mem_after_load:.0f} MiB",
            flush=True,
        )

        synchronizer = _DeviceCompletionBarrier(args.gpu_id)
        vram = VramPeak()
        vram.start()
        group, cameras = create_grouped_cameras(
            scene,
            [
                spawn.CameraDesc(
                    f"university_camera_{index}",
                    width=args.width,
                    height=args.height,
                    headless=True,
                    view_flags=dexsim.render.ViewFlags.COLOR,
                )
                for index in range(args.group_size)
            ],
            [arenas[0]] * args.group_size,
            name="university_preview",
        )
        for camera in cameras:
            camera.enable_postprocessing(False, "OutputSRGB")
            if camera.get_postprocessing_enable("OutputSRGB"):
                raise RuntimeError("splatting previews require output_srgb=False")

        order = list(range(len(viewports)))
        group_size = args.group_size
        chunks = [order[i : i + group_size] for i in range(0, len(order), group_size)]
        frames: dict[int, np.ndarray] = {}
        stats: dict[int, dict] = {}
        chunk_ms: list[dict] = []
        chunk_fps: list[float] = []

        for chunk_index, chunk in enumerate(chunks):
            # pad the last group by repeating its first pose (unused slots)
            padded = chunk + [chunk[0]] * (group_size - len(chunk))
            for slot, viewport_index in enumerate(padded):
                viewport = viewports[viewport_index]
                source_width, source_height = viewport["image_resolution"]
                focal_px = (
                    source_width * viewport["lens_mm"] / viewport["sensor_width_mm"]
                )
                camera = cameras[slot]
                camera.set_near(viewport["clip_start"])
                camera.set_far(viewport["clip_end"])
                camera.set_intrinsic(
                    [
                        focal_px * args.width / source_width,
                        focal_px * args.height / source_height,
                        args.width * 0.5,
                        args.height * 0.5,
                    ]
                )
                camera.set_world_pose(np.asarray(viewport["pose"], dtype=np.float32))
            for _ in range(args.warmup):
                group.apply_ordered()
            synchronizer()
            started = time.perf_counter()
            group.apply_ordered()
            synchronizer()
            render_ms = (time.perf_counter() - started) * 1000.0
            readback_started = time.perf_counter()
            buffer = read_camera_layers(cameras)
            readback_ms = (time.perf_counter() - readback_started) * 1000.0
            expected = (group_size, args.height, args.width)
            if buffer.shape[:3] != expected:
                raise SystemExit(f"unexpected buffer {buffer.shape}")
            fps = 1000.0 * len(chunk) / render_ms if render_ms > 0 else 0.0
            chunk_fps.append(fps)
            chunk_ms.append(
                {
                    "views": len(chunk),
                    "render_ms": round(render_ms, 3),
                    "readback_ms": round(readback_ms, 3),
                    "ms_per_view": round(render_ms / len(chunk), 3),
                    "views_per_second": round(fps, 3),
                }
            )
            for slot, viewport_index in enumerate(chunk):
                frame = np.ascontiguousarray(buffer[slot, ..., :3].astype(np.uint8))
                viewport = viewports[viewport_index]
                frames[viewport_index] = frame
                stats[viewport_index] = build_summary(viewport, frame)
                name = f"view_{viewport['index']:02d}_{viewport['name']}.png"
                Image.fromarray(frame).save(views_dir / name)
            print(
                f"group {chunk_index + 1}/{len(chunks)}: views "
                f"{[viewports[i]['index'] for i in chunk]} "
                f"render {render_ms:.1f} ms ({render_ms / len(chunk):.1f}/view, "
                f"{fps:.2f} views/s), readback {readback_ms:.1f} ms",
                flush=True,
            )

        vram_peak = vram.stop()
        mem_after_render = gpu_mem()
        labels = [f"{viewports[i]['index']:02d} {viewports[i]['name']}" for i in order]
        sheet = contact_sheet(
            [frames[i] for i in order],
            labels,
            args.width,
            args.height,
            mode=mode,
            sidecar=str(sidecar) if sidecar is not None else None,
        )
        sheet_path = output_dir / f"contact_sheet_{mode}_32.png"
        sheet.save(sheet_path)
        wall_npy_path = output_dir / f"wall_{mode}_32.npy"
        np.save(
            wall_npy_path,
            np.stack([frames[i] for i in order]).astype(np.uint8, copy=False),
        )

        summary = {
            "mode": mode,
            "asset": str(ply_path),
            "lod_sidecar": str(sidecar) if sidecar is not None else None,
            "lod_target_px": args.lod_target_px if sidecar is not None else None,
            "lod_max_gaussians": (
                args.lod_max_gaussians if sidecar is not None else None
            ),
            "camera_file": str(camera_file),
            "resolution": [args.width, args.height],
            "source_splats": source_splats,
            "sh_degree": sh_degree,
            "view_count": len(viewports),
            "group_size": group_size,
            "groups": len(chunks),
            "load_s": round(load_s, 3),
            "render_ms_by_group": chunk_ms,
            "fps_median": round(float(np.median(chunk_fps)), 3) if chunk_fps else None,
            "fps_mean": round(float(np.mean(chunk_fps)), 3) if chunk_fps else None,
            "ms_per_view_median": (
                round(float(np.median([row["ms_per_view"] for row in chunk_ms])), 3)
                if chunk_ms
                else None
            ),
            "process_vram_mib": {
                "before": round(mem_before, 1),
                "after_load": round(mem_after_load, 1),
                "after_render": round(mem_after_render, 1),
                "peak_sampled": round(vram_peak, 1),
            },
            "contact_sheet": str(sheet_path),
            "wall_npy": str(wall_npy_path),
            "views": [
                {
                    "index": viewports[i]["index"],
                    "name": viewports[i]["name"],
                    **stats[i],
                    "png": str(
                        views_dir
                        / f"view_{viewports[i]['index']:02d}_{viewports[i]['name']}.png"
                    ),
                }
                for i in order
            ],
        }
        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(f"contact sheet: {sheet_path}", flush=True)
        print(f"summary:       {output_dir / 'summary.json'}", flush=True)
        print(
            f"mode {mode}: median {summary['fps_median']} views/s, "
            f"median {summary['ms_per_view_median']} ms/view, "
            f"peak VRAM {summary['process_vram_mib']['peak_sampled']} MiB",
            flush=True,
        )
        del cameras, group, splat
        return 0
    finally:
        scene.close()
        if vram is not None and vram.is_alive():
            vram.stop()
        if synchronizer is not None:
            synchronizer.close()


if __name__ == "__main__":
    raise SystemExit(main())
