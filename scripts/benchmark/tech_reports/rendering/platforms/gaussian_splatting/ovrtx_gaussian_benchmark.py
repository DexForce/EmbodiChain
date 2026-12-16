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

"""Benchmark OVRTX multi-RenderProduct rendering of one shared 3DGS field.

OVRTX Gaussian rendering is an RTX engine path, so its results belong to the
engine-composition tier. They must not be presented as a pure CUDA rasterizer
comparison against gsplat or DexSim SPLATTING.
"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from ...experiments.gaussian_splatting._paths import DEFAULT_OUTPUT_ROOT
from ...experiments.gaussian_splatting._gaussian_compare_common import (
    SCHEMA_VERSION,
    asset_fingerprint,
    benchmark_camera_pose,
    load_camera_viewports,
    load_gaussian_ply,
    process_gpu_memory_mib,
    summarize_frame_times,
    world_to_raw_point,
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


def _camera_transform(eye, target, up):
    from pxr import Gf

    eye_v = Gf.Vec3d(*(float(value) for value in eye))
    target_v = Gf.Vec3d(*(float(value) for value in target))
    up_v = Gf.Vec3d(*(float(value) for value in up))
    # Gf.SetLookAt returns the world-to-camera view matrix; USD cameras store
    # their local-to-world transform and look along local -Z.
    return Gf.Matrix4d().SetLookAt(eye_v, target_v, up_v).GetInverse()


def _build_stage(
    path: Path,
    *,
    asset_path: Path,
    camera_count: int,
    width: int,
    height: int,
    fx: float,
    fy: float,
    camera_file: Path | None,
) -> tuple[int, int]:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdRender, UsdVol, Vt

    ply = load_gaussian_ply(asset_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    field = UsdVol.ParticleField3DGaussianSplat.Define(stage, "/World/Gaussians")
    field.CreatePositionsAttr().Set(Vt.Vec3fArray.FromNumpy(ply.means))
    field.CreateScalesAttr().Set(Vt.Vec3fArray.FromNumpy(ply.scales))
    # Vt.QuatfArray.FromNumpy accepts XYZW even though Gf prints W first.
    quats_xyzw = np.ascontiguousarray(ply.quats_wxyz[:, (1, 2, 3, 0)], dtype=np.float32)
    field.CreateOrientationsAttr().Set(Vt.QuatfArray.FromNumpy(quats_xyzw))
    field.CreateOpacitiesAttr().Set(Vt.FloatArray.FromNumpy(ply.opacities))
    field.CreateRadianceSphericalHarmonicsDegreeAttr().Set(ply.sh_degree)
    flattened_sh = np.ascontiguousarray(
        ply.sh_coefficients.reshape(-1, 3), dtype=np.float32
    )
    field.CreateRadianceSphericalHarmonicsCoefficientsAttr().Set(
        Vt.Vec3fArray.FromNumpy(flattened_sh)
    )
    field.CreateProjectionModeHintAttr().Set("perspective")
    field.CreateSortingModeHintAttr().Set("zDepth")
    padding = np.max(ply.scales, axis=1) * 3.0
    lower = np.min(ply.means - padding[:, None], axis=0)
    upper = np.max(ply.means + padding[:, None], axis=0)
    field.CreateExtentAttr().Set(
        Vt.Vec3fArray.FromNumpy(
            np.ascontiguousarray(np.stack((lower, upper)), dtype=np.float32)
        )
    )

    render_scope = stage.DefinePrim("/Render", "Scope")
    del render_scope
    vars_scope = stage.DefinePrim("/Render/Vars", "Scope")
    del vars_scope
    color_var = UsdRender.Var.Define(stage, "/Render/Vars/LdrColor")
    color_var.GetSourceNameAttr().Set("LdrColor")

    viewports = (
        load_camera_viewports(camera_file, camera_count)
        if camera_file is not None
        else None
    )
    for index in range(camera_count):
        if viewports is None:
            eye, target, up = benchmark_camera_pose(index, camera_count)
            eye = world_to_raw_point(eye)
            target = world_to_raw_point(target)
            up = world_to_raw_point(up)
            camera_transform = _camera_transform(eye, target, up)
            focal_length = 35.0
            horizontal_aperture = width * focal_length / fx
            vertical_aperture = height * focal_length / fy
            clipping = (0.01, 100.0)
        else:
            viewport = viewports[index]
            camera_transform = Gf.Matrix4d(
                *np.asarray(viewport["pose"], dtype=np.float64).reshape(-1)
            )
            source_width, source_height = viewport["image_resolution"]
            focal_length = viewport["lens_mm"]
            horizontal_aperture = viewport["sensor_width_mm"] * width / source_width
            vertical_aperture = horizontal_aperture * height / width
            clipping = (viewport["clip_start"], viewport["clip_end"])
        camera_path = f"/World/Camera_{index:03d}"
        camera = UsdGeom.Camera.Define(stage, camera_path)
        camera.CreateFocalLengthAttr().Set(focal_length)
        camera.CreateHorizontalApertureAttr().Set(horizontal_aperture)
        camera.CreateVerticalApertureAttr().Set(vertical_aperture)
        camera.CreateClippingRangeAttr().Set(Gf.Vec2f(*clipping))
        UsdGeom.Xformable(camera).AddTransformOp().Set(camera_transform)

        product_path = f"/Render/Camera_{index:03d}"
        product = UsdRender.Product.Define(stage, product_path)
        product.GetResolutionAttr().Set(Gf.Vec2i(width, height))
        product.GetCameraRel().SetTargets([camera_path])
        product.GetOrderedVarsRel().SetTargets(["/Render/Vars/LdrColor"])
        product.GetPrim().CreateAttribute(
            "omni:rtx:rendermode", Sdf.ValueTypeNames.Token
        ).Set("RealTimePathTracing")
        product.GetPrim().CreateAttribute(
            "omni:rtx:background:source:type", Sdf.ValueTypeNames.Token
        ).Set("sky")
        product.GetPrim().CreateAttribute(
            "omni:rtx:rt:ecoMode:enabled", Sdf.ValueTypeNames.Bool
        ).Set(False)

    stage.GetRootLayer().customLayerData = {
        "dexsimBenchmarkSchema": SCHEMA_VERSION,
        "sourceAsset": str(asset_path.absolute()),
        "sourceSize": str(asset_path.stat().st_size),
        "cameraCount": str(camera_count),
    }
    stage.GetRootLayer().Save()
    return ply.vertex_count, ply.sh_degree


def _default_stage_path(args: argparse.Namespace, fingerprint: Dict[str, Any]) -> Path:
    tag = fingerprint["sha256"][:16]
    return Path(os.environ.get("TMPDIR", str(DEFAULT_OUTPUT_ROOT / "scratch"))) / (
        f"dexsim_ovrtx_3dgs_{tag}_c{args.camera_count}_"
        f"{args.width}x{args.height}_f{args.fx:g}_{args.fy:g}.usdc"
    )


def run(args: argparse.Namespace) -> Dict[str, Any]:
    if args.camera_motion != "static":
        raise ValueError(
            "the OVRTX adapter currently supports only static cameras; use "
            "static results for the cross-renderer table"
        )
    import ovrtx
    import ovstage

    fingerprint = asset_fingerprint(args.ply)
    stage_path = args.stage_cache or _default_stage_path(args, fingerprint)
    conversion_ms = 0.0
    if args.rebuild_stage or not stage_path.is_file():
        started = time.perf_counter()
        gaussian_count, sh_degree = _build_stage(
            stage_path,
            asset_path=args.ply,
            camera_count=args.camera_count,
            width=args.width,
            height=args.height,
            fx=args.fx,
            fy=args.fy,
            camera_file=args.camera_file,
        )
        conversion_ms = (time.perf_counter() - started) * 1000.0
    else:
        # PLY parsing is intentionally outside frame timing. It validates the
        # cached stage's expected scene cardinality and SH tier.
        ply = load_gaussian_ply(args.ply)
        gaussian_count = ply.vertex_count
        sh_degree = ply.sh_degree

    process_memory_before = process_gpu_memory_mib(args.gpu_id)
    renderer_started = time.perf_counter()
    renderer = ovrtx.Renderer(
        ovrtx.RendererConfig(
            active_cuda_gpus=str(args.gpu_id),
            enable_profiling=False,
            keep_system_alive=True,
        )
    )
    renderer_create_ms = (time.perf_counter() - renderer_started) * 1000.0
    stage = ovstage.Stage("dexsim.benchmark.gaussian-compare")
    renderer.attach_ovstage(stage)
    open_started = time.perf_counter()
    ordinal = 1
    ovstage.population.open_usd(stage, str(stage_path), ordinal=ordinal)
    stage.advance_write_floor(ordinal, ovstage.Scope.ALL).wait()
    stage_open_ms = (time.perf_counter() - open_started) * 1000.0
    render_products = {
        f"/Render/Camera_{index:03d}" for index in range(args.camera_count)
    }

    try:
        first_started = time.perf_counter()
        products = renderer.step(
            render_products=render_products,
            delta_time=1.0 / 60.0,
            ordinal=ordinal,
        )
        first_frame_ms = (time.perf_counter() - first_started) * 1000.0
        del products
        for _ in range(args.warmup):
            products = renderer.step(
                render_products=render_products,
                delta_time=1.0 / 60.0,
                ordinal=ordinal,
            )
            del products
        process_memory_after_warmup = process_gpu_memory_mib(args.gpu_id)

        frame_ms = []
        products = None
        for _ in range(args.measure):
            started_ns = time.perf_counter_ns()
            products = renderer.step(
                render_products=render_products,
                delta_time=1.0 / 60.0,
                ordinal=ordinal,
            )
            frame_ms.append((time.perf_counter_ns() - started_ns) / 1.0e6)
            if _ + 1 != args.measure:
                del products
                products = None

        if products is None:
            raise RuntimeError("OVRTX returned no final products")
        sample_product = products[sorted(render_products)[0]]
        sample_frame = sample_product.frames[0]
        mapped = sample_frame.render_vars["LdrColor"].map(device=ovrtx.Device.CPU)
        sample = np.from_dlpack(mapped)
        output_mean = float(sample[..., :3].mean())
        output_nonzero_fraction = float(np.count_nonzero(sample[..., :3])) / float(
            sample[..., :3].size
        )
        sample_output = None
        if args.sample_output is not None:
            from PIL import Image

            sample_output = str(args.sample_output.resolve())
            args.sample_output.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.ascontiguousarray(sample[..., :3])).save(
                args.sample_output
            )
        del sample
        mapped.unmap()
        del mapped, sample_frame, sample_product, products
        process_memory_after_measure = process_gpu_memory_mib(args.gpu_id)

        metrics = summarize_frame_times(
            frame_ms,
            camera_count=args.camera_count,
            width=args.width,
            height=args.height,
            gaussian_count=gaussian_count,
            single_camera_mean_ms=args.single_camera_mean_ms,
        )
        metrics.update(
            {
                "output_mean_rgba8": output_mean,
                "output_nonzero_fraction": output_nonzero_fraction,
            }
        )
        ovrtx_root = (
            args.ovrtx_source_root.resolve()
            if args.ovrtx_source_root is not None
            else Path(ovrtx.__file__).resolve().parents[1]
        )
        return {
            "schema": SCHEMA_VERSION,
            "status": "ok",
            "engine": "ovrtx",
            "comparison_tier": "engine-composition",
            "render_mode": "RealTimePathTracing",
            "batch_api": "multiple RenderProducts in one renderer.step",
            "timing_boundary": "blocking renderer.step without CPU AOV mapping",
            "engine_version": getattr(ovrtx, "__version__", None),
            "engine_commit": _git_commit(ovrtx_root),
            "asset": fingerprint,
            "stage_cache": str(stage_path),
            "stage_size_bytes": stage_path.stat().st_size,
            "gaussian_count": gaussian_count,
            "sh_degree": sh_degree,
            "camera_count": args.camera_count,
            "resolution": [args.width, args.height],
            "fx_fy": [args.fx, args.fy],
            "camera_motion": args.camera_motion,
            "aovs": ["LdrColor"],
            "warmup_frames": args.warmup,
            "measure_frames": args.measure,
            "stage_conversion_ms": conversion_ms,
            "renderer_create_ms": renderer_create_ms,
            "stage_open_ms": stage_open_ms,
            "first_frame_ms": first_frame_ms,
            "process_memory_before_mib": process_memory_before,
            "process_memory_after_warmup_mib": process_memory_after_warmup,
            "process_memory_after_measure_mib": process_memory_after_measure,
            "sample_output": sample_output,
            "metrics": metrics,
            "runtime": {
                "python": platform.python_version(),
                "gpu_id": args.gpu_id,
                "pid": os.getpid(),
            },
        }
    finally:
        renderer.detach_ovstage()
        stage.destroy()
        renderer.destroy()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ply", type=Path, required=True)
    parser.add_argument("--camera-count", type=int, required=True)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fx", type=float, default=600.0)
    parser.add_argument("--fy", type=float, default=600.0)
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--measure", type=int, default=100)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument(
        "--camera-motion", choices=("static", "orbit"), default="static"
    )
    parser.add_argument("--camera-file", type=Path)
    parser.add_argument("--single-camera-mean-ms", type=float, default=0.0)
    parser.add_argument("--stage-cache", type=Path)
    parser.add_argument("--ovrtx-source-root", type=Path)
    parser.add_argument("--rebuild-stage", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sample-output", type=Path)
    return parser


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    write_result(arguments.output, run(arguments))
