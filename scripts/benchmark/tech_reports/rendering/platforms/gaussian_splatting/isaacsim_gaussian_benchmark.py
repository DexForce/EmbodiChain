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
"""Benchmark Isaac Sim's native RTX Gaussian field with shared viewport cameras.

Run with an isolated Isaac Sim 6.2 / Python 3.12 interpreter. PLY decoding,
SimulationApp startup, first frame, and RGB readback are outside steady-state
frame timing. One blocking Replicator step renders every attached RenderProduct.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import math
import os
import platform
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from ...experiments.gaussian_splatting._paths import ASSETS_DIR
from ...experiments.gaussian_splatting._gaussian_comparison_modes import (
    load_relighting_rig,
    relighting_gaussian_pose,
    relighting_lights,
)
from ...experiments.gaussian_splatting._gaussian_relighting_scene import (
    animation_metadata,
    mesh_states,
)

from ...experiments.gaussian_splatting._gaussian_compare_common import (
    SCHEMA_VERSION,
    asset_fingerprint,
    load_camera_viewports,
    load_gaussian_ply,
    process_gpu_memory_mib,
    save_rgb_capture,
    summarize_frame_times,
    viewport_camera_matrices,
    write_result,
)

__all__ = ["build_parser", "run"]


def _author_field(stage: Any, ply: Any) -> None:
    """Author activated PLY attributes without changing asset coordinates."""
    from pxr import Sdf, Usd, UsdGeom, Vt

    definition = Usd.SchemaRegistry().FindConcretePrimDefinition(
        "ParticleField3DGaussianSplat"
    )
    if definition is None:
        raise RuntimeError(
            "Native ParticleField3DGaussianSplat USD schema is not registered"
        )
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    # Isaac Sim 6.2 ships this as an NVIDIA resource schema, without a Python
    # UsdVol class. Author its registered native USD attributes directly.
    UsdGeom.Xform.Define(stage, "/World/Capture")
    field = stage.DefinePrim("/World/Capture/Gaussians", "ParticleField3DGaussianSplat")
    field.CreateAttribute(
        "positions", Sdf.ValueTypeNames.Point3fArray, custom=False
    ).Set(Vt.Vec3fArray.FromNumpy(ply.means))
    field.CreateAttribute("scales", Sdf.ValueTypeNames.Float3Array, custom=False).Set(
        Vt.Vec3fArray.FromNumpy(ply.scales)
    )
    xyzw = np.ascontiguousarray(ply.quats_wxyz[:, (1, 2, 3, 0)])
    field.CreateAttribute(
        "orientations", Sdf.ValueTypeNames.QuatfArray, custom=False
    ).Set(Vt.QuatfArray.FromNumpy(xyzw))
    field.CreateAttribute("opacities", Sdf.ValueTypeNames.FloatArray, custom=False).Set(
        Vt.FloatArray.FromNumpy(ply.opacities)
    )
    field.CreateAttribute(
        "radiance:sphericalHarmonicsDegree",
        Sdf.ValueTypeNames.Int,
        custom=False,
        variability=Sdf.VariabilityUniform,
    ).Set(ply.sh_degree)
    coefficients = np.ascontiguousarray(ply.sh_coefficients.reshape(-1, 3))
    field.CreateAttribute(
        "radiance:sphericalHarmonicsCoefficients",
        Sdf.ValueTypeNames.Float3Array,
        custom=False,
    ).Set(Vt.Vec3fArray.FromNumpy(coefficients))
    for name, value in (
        ("projectionModeHint", "perspective"),
        ("sortingModeHint", "zDepth"),
    ):
        field.CreateAttribute(
            name,
            Sdf.ValueTypeNames.Token,
            custom=False,
            variability=Sdf.VariabilityUniform,
        ).Set(value)
    padding = np.max(ply.scales, axis=1)[:, None] * 3.0
    bounds = np.stack(
        ((ply.means - padding).min(axis=0), (ply.means + padding).max(axis=0))
    )
    field.CreateAttribute("extent", Sdf.ValueTypeNames.Float3Array, custom=False).Set(
        Vt.Vec3fArray.FromNumpy(bounds.astype(np.float32))
    )


def _author_cameras(stage: Any, args: argparse.Namespace) -> list[str]:
    """Author matching USD cameras using Gf row-vector transforms."""
    from pxr import Gf, UsdGeom

    viewports = load_camera_viewports(args.camera_file, args.camera_count)
    _, intrinsics = viewport_camera_matrices(viewports, args.width, args.height)
    paths: list[str] = []
    for index, (viewport, intrinsic) in enumerate(zip(viewports, intrinsics)):
        path = f"/World/BenchmarkCamera_{index:03d}"
        camera = UsdGeom.Camera.Define(stage, path)
        focal_length = float(viewport["lens_mm"])
        camera.CreateFocalLengthAttr().Set(focal_length)
        camera.CreateHorizontalApertureAttr().Set(
            float(args.width * focal_length / intrinsic[0, 0])
        )
        camera.CreateVerticalApertureAttr().Set(
            float(args.height * focal_length / intrinsic[1, 1])
        )
        camera.CreateClippingRangeAttr().Set(
            Gf.Vec2f(float(viewport["clip_start"]), float(viewport["clip_end"]))
        )
        # Match the reference Garden's neutral radiance-to-image exposure.
        # The Kit defaults (f/5, 1/50 s) attenuate linear HdrColor readback.
        camera.CreateExposureAttr().Set(0.0)
        camera.CreateExposureFStopAttr().Set(1.0)
        camera.CreateExposureIsoAttr().Set(100.0)
        camera.CreateExposureTimeAttr().Set(1.0)
        camera.CreateExposureResponsivityAttr().Set(1.0)
        # Common poses multiply column vectors; Gf matrices multiply row vectors.
        matrix = np.asarray(viewport["pose"], dtype=np.float64).T
        UsdGeom.Xformable(camera).AddTransformOp().Set(Gf.Matrix4d(*matrix.ravel()))
        paths.append(path)
    return paths


def _author_mesh_props(stage: Any, rig: dict[str, Any]) -> list[Any]:
    """Bind the reference OmniPBR/OmniGlass materials and world-space meshes."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    materials = {}
    ops = []
    for state in mesh_states(rig, 0):
        spec = state["material"]
        if spec["name"] not in materials:
            path = f"/World/Materials/{spec['name']}"
            material = UsdShade.Material.Define(stage, path)
            shader = UsdShade.Shader.Define(stage, path + "/Shader")
            glass = bool(spec.get("transmission", 0.0))
            module = "OmniGlass" if glass else "OmniPBR"
            shader.SetSourceAsset(Sdf.AssetPath(module + ".mdl"), "mdl")
            shader.SetSourceAssetSubIdentifier(module, "mdl")
            output = shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
            output.SetRenderType("material")
            material.CreateSurfaceOutput("mdl").ConnectToSource(output)
            inputs = (
                [
                    (
                        "glass_color",
                        Sdf.ValueTypeNames.Color3f,
                        Gf.Vec3f(*spec["base_color"]),
                    ),
                    ("frosting_roughness", Sdf.ValueTypeNames.Float, spec["roughness"]),
                    ("glass_ior", Sdf.ValueTypeNames.Float, spec.get("ior", 1.5)),
                ]
                if glass
                else [
                    (
                        "diffuse_color_constant",
                        Sdf.ValueTypeNames.Color3f,
                        Gf.Vec3f(*spec["base_color"]),
                    ),
                    (
                        "metallic_constant",
                        Sdf.ValueTypeNames.Float,
                        spec.get("metallic", 0.0),
                    ),
                    (
                        "reflection_roughness_constant",
                        Sdf.ValueTypeNames.Float,
                        spec["roughness"],
                    ),
                    (
                        "enable_emission",
                        Sdf.ValueTypeNames.Bool,
                        bool(spec.get("emission_intensity", 0.0)),
                    ),
                    (
                        "emissive_color",
                        Sdf.ValueTypeNames.Color3f,
                        Gf.Vec3f(*spec.get("emission", [0.0, 0.0, 0.0])),
                    ),
                    (
                        "emissive_intensity",
                        Sdf.ValueTypeNames.Float,
                        # OmniPBR's diffuse EDF takes radiant exitance M;
                        # DexSim's material emission is radiance L = M / PI.
                        math.pi * spec.get("emission_intensity", 0.0),
                    ),
                ]
            )
            for name, kind, value in inputs:
                shader.CreateInput(name, kind).Set(value)
            materials[spec["name"]] = material
        path = f"/World/MeshProps/{state['name']}"
        if state["shape"] == "sphere":
            shape = UsdGeom.Sphere.Define(stage, path)
            shape.CreateRadiusAttr().Set(state["size"])
        else:
            shape = UsdGeom.Cube.Define(stage, path)
            shape.CreateSizeAttr().Set(state["size"])
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(materials[spec["name"]])
        op = shape.AddTransformOp()
        op.Set(Gf.Matrix4d(*np.asarray(state["pose"], dtype=np.float64).T.ravel()))
        ops.append(op)
    return ops


def _author_relighting(stage: Any, rig: dict[str, Any], mdl_path: Path) -> None:
    """Bind SH diffuse/fill shading and the shared point lights."""
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

    pose = np.asarray(relighting_gaussian_pose(rig), dtype=np.float64).T
    UsdGeom.Xformable(stage.GetPrimAtPath("/World/Capture")).AddTransformOp().Set(
        Gf.Matrix4d(*pose.ravel())
    )

    material = UsdShade.Material.Define(stage, "/World/SHDiffuse")
    shader = UsdShade.Shader.Define(stage, "/World/SHDiffuse/Shader")
    shader.SetSourceAsset(Sdf.AssetPath(str(mdl_path)), "mdl")
    shader.SetSourceAssetSubIdentifier(mdl_path.stem, "mdl")
    if mdl_path.stem == "GardenSHDiffuse":
        shader.CreateInput("ambient", Sdf.ValueTypeNames.Float).Set(
            float(rig.get("gaussian_ambient", 0.0))
        )
    output = shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    output.SetRenderType("material")
    material.CreateSurfaceOutput("mdl").ConnectToSource(output)
    field = stage.GetPrimAtPath("/World/Capture/Gaussians")
    UsdShade.MaterialBindingAPI.Apply(field).Bind(material)
    field.CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(
        False
    )
    for index, spec in enumerate(relighting_lights(rig)):
        light = UsdLux.SphereLight.Define(stage, f"/World/Relighting_{index}")
        light.CreateRadiusAttr().Set(float(spec.get("radius", 0.025)))
        light.CreateTreatAsPointAttr().Set(True)
        light.CreateNormalizeAttr().Set(True)
        light.CreateIntensityAttr().Set(spec["intensity"])
        light.CreateColorAttr().Set(Gf.Vec3f(*spec["color"]))
        light.AddTranslateOp().Set(Gf.Vec3d(*spec["position"]))
        shadow = UsdLux.ShadowAPI.Apply(light.GetPrim()).CreateShadowEnableAttr()
        shadow.Set(True)
        if shadow.Get() is not True:
            raise RuntimeError(f"failed to enable shadows for {spec['name']}")


def _configure_renderer(max_bounces: int = 8) -> dict[str, Any]:
    """Use native display output with fixed exposure and DLSS reconstruction."""
    import carb.settings

    values = {
        "/rtx/rendermode": "RealTimePathTracing",
        "/renderer/multiGpu/enabled": False,
        "/rtx/ecoMode/enabled": False,
        "/rtx/shadows/enabled": True,
        "/rtx/hydra/supportMultiTickRate": False,
        "/rtx/rendering/perSensorTickTlas": False,
        "/rtx/background/source/type": 2,
        "/rtx/background/source/color": [0.0, 0.0, 0.0],
        "/rtx-transient/dlssg/enabled": False,
        "/rtx-transient/aov/enableRtxAovs": True,
        "/rtx-transient/aov/enableRtxAovsSecondary": True,
        "/rtx/gaussian/skipTonemapping/enabled": False,
        "/rtx/rtpt/gaussian/skipTonemapping/enabled": False,
        # Max Bounces=2 disables indirect diffuse. Permit GI and explicitly
        # sample the emissive mesh props, matching the working OVRTX setup.
        "/rtx/rtpt/maxBounces": max_bounces,
        "/rtx/rtpt/maxSpecularAndTransmissionBounces": 8,
        "/rtx/rtpt/extraSpecularAndTransmissiveBounces": max(0, 8 - max_bounces),
        "/rtx/rtpt/ris/meshLights": True,
        "/rtx/rtpt/cached/enabled": True,
        "/rtx/rtpt/lightcache/cached/enabled": True,
        "/rtx/rtpt/spp": 1,
        # Native Modified Reinhard, with fixed camera exposure and display sRGB.
        "/rtx/post/tonemap/op": 3,
        "/rtx/post/tonemap/enableSrgbToGamma": True,
        "/rtx/post/tonemap/colorMode": 0,
        "/rtx/post/tonemap/whiteScale": 40.2,
        "/rtx/post/tonemap/maxWhiteLuminance": 10.0,
        "/rtx/post/aa/op": 4,
        "/rtx/post/dlss/execMode": 3,
        "/rtx/post/histogram/enabled": False,
        "/app/asyncRendering": False,
        "/omni/replicator/asyncRendering": False,
        "/omni/replicator/captureOnPlay": False,
    }
    settings = carb.settings.get_settings()
    for key, value in values.items():
        settings.set(key, value)
    return values


def _configure_render_product(stage: Any, product: Any, max_bounces: int = 8) -> None:
    """Author the full RTPT lighting and native display settings on a product."""
    from pxr import Sdf

    prim = stage.GetPrimAtPath(product.path)
    for name, kind, value in (
        ("rtpt:maxBounces", Sdf.ValueTypeNames.UInt, max_bounces),
        ("rtpt:ris:meshLights", Sdf.ValueTypeNames.Bool, True),
        (
            "rtpt:extraSpecularAndTransmissiveBounces",
            Sdf.ValueTypeNames.UInt,
            max(0, 8 - max_bounces),
        ),
        ("rtpt:spp", Sdf.ValueTypeNames.UInt, 1),
        ("gaussian:skipTonemapping:enabled", Sdf.ValueTypeNames.Bool, False),
        ("post:tonemap:operator", Sdf.ValueTypeNames.Token, "modifiedReinhard"),
        ("post:tonemap:enableSrgbToGamma", Sdf.ValueTypeNames.Bool, True),
        ("post:tonemap:colorMode", Sdf.ValueTypeNames.Token, "sRGBLinear"),
        ("post:tonemap:whiteScale", Sdf.ValueTypeNames.Float, 40.2),
        ("post:tonemap:maxWhiteLuminance", Sdf.ValueTypeNames.Float, 10.0),
        ("rtpt:gaussian:nonStochastic:enabled", Sdf.ValueTypeNames.Bool, False),
    ):
        prim.CreateAttribute("omni:rtx:" + name, kind).Set(value)


def _srgb_rgb8(frame: np.ndarray) -> np.ndarray:
    """Keep renderer-produced LdrColor bytes, which already include display sRGB."""
    if frame.ndim != 3 or frame.shape[-1] != 4 or frame.dtype != np.uint8:
        raise RuntimeError(
            f"invalid display LdrColor output: {frame.shape}/{frame.dtype}"
        )
    return np.ascontiguousarray(frame[..., :3])


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Run completed-batch wall timing, then save all RGB layers for quality."""
    rig = load_relighting_rig(args.relighting_rig)
    mdl_path = args.relighting_mdl.expanduser().resolve()
    if not mdl_path.is_file():
        raise ValueError(f"Gaussian diffuse MDL not found: {mdl_path}")
    if rig.get("gaussian_ambient", 0.0) and mdl_path.stem != "GardenSHDiffuse":
        raise ValueError(
            "nonzero gaussian_ambient requires GardenSHDiffuse.mdl; omit the MDL override to use the bundled shader"
        )
    if args.camera_motion != "static":
        raise ValueError(
            "Isaac Sim viewport comparison requires --camera-motion static"
        )
    if args.measure < 1 or args.warmup < 0 or args.max_bounces < 1:
        raise ValueError("measure must be positive and warmup nonnegative")
    fingerprint = asset_fingerprint(args.ply)
    decode_start = time.perf_counter()
    ply = load_gaussian_ply(args.ply)
    decode_ms = (time.perf_counter() - decode_start) * 1000.0
    # Omniverse modules must be imported after SimulationApp starts.
    from isaacsim import SimulationApp

    if SimulationApp is None:
        raise RuntimeError(
            "SimulationApp is unavailable; install isaacsim-core==6.2.0.0"
        )
    before = process_gpu_memory_mib(args.gpu_id)
    startup = time.perf_counter()
    isaac_root = Path(
        importlib.metadata.distribution("isaacsim").locate_file("isaacsim")
    ).resolve()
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
                "--/app/asyncRendering=false",
                "--/renderer/multiGpu/enabled=false",
                "--/rtx-transient/aov/enableRtxAovs=true",
                "--/rtx-transient/aov/enableRtxAovsSecondary=true",
                *(
                    ["--/app/extensions/registryEnabled=false"]
                    if args.offline_extensions
                    else []
                ),
                "--ext-folder",
                str(isaac_root / "exts"),
                "--ext-folder",
                str(isaac_root / "extscache"),
                "--ext-folder",
                str(isaac_root / "apps"),
            ],
        },
        experience=str(args.experience.resolve()),
    )
    startup_ms = (time.perf_counter() - startup) * 1000.0
    products: list[Any] = []
    annotators: list[Any] = []
    exit_code = 1
    try:
        import omni.kit.app
        import omni.replicator.core as rep
        import omni.usd

        renderer_settings = _configure_renderer(args.max_bounces)
        context = omni.usd.get_context()
        context.new_stage()
        stage = context.get_stage()
        build_start = time.perf_counter()
        _author_field(stage, ply)
        _author_relighting(stage, rig, mdl_path)
        mesh_ops = _author_mesh_props(stage, rig)

        def update_meshes(frame_index: int) -> None:
            from pxr import Gf

            for op, state in zip(mesh_ops, mesh_states(rig, frame_index)):
                op.Set(
                    Gf.Matrix4d(*np.asarray(state["pose"], dtype=np.float64).T.ravel())
                )

        camera_paths = _author_cameras(stage, args)
        gaussian_count, sh_degree = ply.vertex_count, ply.sh_degree
        del ply
        tile_layout = None
        if args.batch_api == "tiled":
            from pxr import UsdRender

            product = rep.create.render_product_tiled(
                cameras=camera_paths,
                tile_resolution=(args.width, args.height),
                force_new=True,
                name="DexShopTiled",
            )
            render_product = UsdRender.Product.Get(stage, product.path)
            atlas_width, atlas_height = map(
                int, render_product.GetResolutionAttr().Get()
            )
            if atlas_width % args.width or atlas_height % args.height:
                raise RuntimeError(
                    "Native tiled atlas does not contain integral camera tiles"
                )
            columns, rows = atlas_width // args.width, atlas_height // args.height
            if columns * rows < args.camera_count:
                raise RuntimeError(
                    "Native tiled atlas is smaller than the camera batch"
                )
            targets = [str(path) for path in render_product.GetCameraRel().GetTargets()]
            if targets != camera_paths:
                raise RuntimeError(
                    "Native tiled camera order differs from viewport order"
                )
            tile_layout = {
                "columns": columns,
                "rows": rows,
                "atlas_resolution": [atlas_width, atlas_height],
                "tile_resolution": [args.width, args.height],
                "valid_tiles": args.camera_count,
                "padding_tiles": columns * rows - args.camera_count,
            }
            products.append(product)
        else:
            products.extend(
                rep.create.render_product(path, (args.width, args.height))
                for path in camera_paths
            )
        for product in products:
            _configure_render_product(stage, product, args.max_bounces)
            annotator = rep.AnnotatorRegistry.get_annotator(
                "LdrColor", device=f"cuda:{args.gpu_id}"
            )
            annotator.attach(product)
            annotators.append(annotator)
        stage_build_ms = (time.perf_counter() - build_start) * 1000.0
        # Explicit synchronous completion; some Replicator versions expose a
        # wait_for_render flag, while older versions always block in step().
        step_kwargs: dict[str, Any] = {
            "rt_subframes": 1,
            "delta_time": 0.0,
            "pause_timeline": True,
        }
        if "wait_for_render" in inspect.signature(rep.orchestrator.step).parameters:
            step_kwargs["wait_for_render"] = True
        first = time.perf_counter()
        rep.orchestrator.step(**step_kwargs)
        first_frame_ms = (time.perf_counter() - first) * 1000.0
        for frame in range(args.warmup):
            update_meshes(frame + 1)
            rep.orchestrator.step(**step_kwargs)
        initial_mesh_poses = [np.asarray(op.Get()).T.tolist() for op in mesh_ops]
        initial_capture_output = None
        initial_sample_output = None
        if mesh_ops and args.capture_output is not None:
            initial_frames = []
            initial_hdr = []
            for annotator in annotators:
                hdr = np.asarray(annotator.get_data(device="cpu", do_array_copy=True))
                initial_hdr.append(hdr)
                initial_frame = _srgb_rgb8(hdr)
                if tile_layout is None:
                    initial_frames.append(np.ascontiguousarray(initial_frame))
                else:
                    columns = tile_layout["columns"]
                    for camera_index in range(args.camera_count):
                        row, col = divmod(camera_index, columns)
                        initial_frames.append(
                            np.ascontiguousarray(
                                initial_frame[
                                    row * args.height : (row + 1) * args.height,
                                    col * args.width : (col + 1) * args.width,
                                ]
                            )
                        )
            try:
                initial_capture_output = save_rgb_capture(
                    args.capture_output.with_name(
                        args.capture_output.stem + "_initial.npy"
                    ),
                    np.stack(initial_frames),
                )
            except RuntimeError as error:
                diagnostic = args.capture_output.with_name(
                    args.capture_output.stem + "_initial_srgb.npy"
                )
                diagnostic.parent.mkdir(parents=True, exist_ok=True)
                np.save(diagnostic, np.stack(initial_hdr), allow_pickle=False)
                raise RuntimeError(
                    f"{error}; LdrColor min={min(float(frame.min()) for frame in initial_hdr)}, max={max(float(frame.max()) for frame in initial_hdr)}; saved {diagnostic}"
                ) from error
            if args.sample_output is not None:
                from PIL import Image

                initial_path = args.sample_output.with_name(
                    args.sample_output.stem + "_initial.png"
                )
                initial_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(initial_frames[0]).save(initial_path)
                initial_sample_output = str(initial_path.resolve())
        after_warmup = process_gpu_memory_mib(args.gpu_id)
        frame_ms: list[float] = []
        for frame in range(args.measure):
            start = time.perf_counter() if not args.capture_only else 0
            update_meshes(args.warmup + frame + 1)
            rep.orchestrator.step(**step_kwargs)
            if not args.capture_only:
                frame_ms.append((time.perf_counter() - start) * 1000.0)
        after_measure = process_gpu_memory_mib(args.gpu_id)
        mesh_motion = animation_metadata(
            rig,
            args.warmup + args.measure,
            initial_mesh_poses,
            [np.asarray(op.Get()).T.tolist() for op in mesh_ops],
            initial_frame=args.warmup,
        )
        captures: list[np.ndarray] = []
        for index, annotator in enumerate(annotators):
            frame = np.asarray(annotator.get_data(device="cpu", do_array_copy=True))
            if tile_layout is None:
                expected_shape = (args.height, args.width, 4)
            else:
                atlas_width, atlas_height = tile_layout["atlas_resolution"]
                expected_shape = (atlas_height, atlas_width, 4)
            if frame.shape != expected_shape:
                raise RuntimeError(
                    f"render product {index} has invalid LdrColor shape: {frame.shape}; expected {expected_shape}"
                )
            frame = _srgb_rgb8(frame)
            if tile_layout is None:
                captures.append(np.ascontiguousarray(frame[..., :3]))
            else:
                columns = tile_layout["columns"]
                for camera_index in range(args.camera_count):
                    row, column = divmod(camera_index, columns)
                    captures.append(
                        np.ascontiguousarray(
                            frame[
                                row * args.height : (row + 1) * args.height,
                                column * args.width : (column + 1) * args.width,
                                :3,
                            ]
                        )
                    )
        capture = np.stack(captures)
        try:
            capture_output = save_rgb_capture(args.capture_output, capture)
        except RuntimeError as error:
            rejected_path = None
            if args.capture_output is not None:
                rejected_path = args.capture_output.with_suffix(".rejected.npy")
                rejected_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(rejected_path, capture, allow_pickle=False)
            raise RuntimeError(
                f"{error}; RGB8 range={capture.min()}..{capture.max()}, "
                f"mean={capture.mean():.6f}, spatial_std={capture.std(axis=(1, 2)).mean():.6f}; "
                f"rejected capture: {rejected_path}"
            ) from error
        if args.sample_output is not None:
            from PIL import Image

            args.sample_output.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(capture[0]).save(args.sample_output)
        metrics = (
            {}
            if args.capture_only
            else summarize_frame_times(
                frame_ms,
                camera_count=args.camera_count,
                width=args.width,
                height=args.height,
                gaussian_count=gaussian_count,
                single_camera_mean_ms=args.single_camera_mean_ms,
            )
        )
        emissive_transport = None
        extension_manager = omni.kit.app.get_app().get_extension_manager()
        enabled_extensions = [
            entry["id"]
            for entry in extension_manager.get_extensions()
            if extension_manager.is_extension_enabled(entry["id"])
        ]
        _, calibrated_intrinsics = viewport_camera_matrices(
            load_camera_viewports(args.camera_file, args.camera_count),
            args.width,
            args.height,
        )
        result = {
            "schema": SCHEMA_VERSION,
            "status": "ok",
            "engine": "isaacsim",
            "engine_version": importlib.metadata.version("isaacsim"),
            "kernel_version": importlib.metadata.version("isaacsim-kernel"),
            "enabled_extensions": enabled_extensions,
            "offline_extensions": args.offline_extensions,
            "comparison_tier": "engine-composition",
            "comparison": "relighting",
            "capture_only": args.capture_only,
            "scene_count": 1,
            "gaussian_instance_count": 1,
            "batch_scene_layout": "shared-scene",
            "output_srgb": True,
            "output_color_space": "sRGB",
            "output_transfer": "native Modified Reinhard tone mapping and sRGB; no additional transfer",
            "tone_mapping": {
                "enabled": True,
                "operator": "modified-reinhard",
                "exposure": 1.0,
            },
            "render_product_tonemap": {
                "operator": "modifiedReinhard",
                "enableSrgbToGamma": True,
                "colorMode": "sRGBLinear",
                "whiteScale": 40.2,
                "maxWhiteLuminance": 10.0,
            },
            "camera_exposure": {
                "exposure": 0.0,
                "f_stop": 1.0,
                "iso": 100.0,
                "time": 1.0,
                "responsivity": 1.0,
            },
            "mesh_animation": mesh_motion,
            "initial_capture_output": initial_capture_output,
            "initial_sample_output": initial_sample_output,
            "shading_mode": mdl_path.stem,
            "reconstruction_mode": "DLSS_RR",
            "dlss_quality": "dlaa",
            "relighting_rig": asset_fingerprint(args.relighting_rig),
            "relighting_mdl": asset_fingerprint(mdl_path),
            "indirect_lighting_enabled": True,
            "isaac_lighting_profile": "full-effects",
            "mesh_light_sampling_enabled": True,
            "path_budgets": {
                "max_bounces": args.max_bounces,
                "extra_specular_and_transmission_bounces": max(0, 8 - args.max_bounces),
                "samples_per_pixel": 1,
            },
            "emissive_transport": emissive_transport,
            "gs_shadow_on_gs": True,
            "shadow_policy": "requested enabled for meshes and Gaussian fields (doNotCastShadows=False)",
            "light_shadows_enabled": True,
            "point_light_count": len(rig["lights"]),
            "relighting_lights": [
                dict(spec, shadows_enabled=True) for spec in relighting_lights(rig)
            ],
            "relighting_settings": {
                "ambient": rig.get("gaussian_ambient", 0.0),
                "ambient_model": "constant SH0-albedo fill; not traced GI",
                "emission_intensity_to_mdl_scale": math.pi,
                "emission_units": "rig radiance converted to OmniPBR radiant exitance",
            },
            "gaussian_pose": relighting_gaussian_pose(rig),
            "secondary_geometry": "native-gaussians",
            "render_mode": "RealTimePathTracing",
            "reconstruction": "native-resolution DLAA with mandatory RTX DLSS Ray Reconstruction",
            "batch_api_mode": args.batch_api,
            "batch_api": (
                "one rep.create.render_product_tiled in one blocking Replicator step"
                if args.batch_api == "tiled"
                else "multiple RenderProducts in one blocking Replicator step"
            ),
            "render_product_count": len(products),
            "render_product_paths": [product.path for product in products],
            "tile_layout": tile_layout,
            "timing_boundary": (
                "unmeasured quality rendering"
                if args.capture_only
                else "mesh-pose update and blocking rep.orchestrator.step; RGB readback excluded"
            ),
            "renderer_settings": renderer_settings,
            "experience": asset_fingerprint(args.experience),
            "asset": fingerprint,
            "gaussian_count": gaussian_count,
            "sh_degree": sh_degree,
            "camera_file": asset_fingerprint(args.camera_file),
            "camera_count": args.camera_count,
            "resolution": [args.width, args.height],
            "fx_fy": [
                float(calibrated_intrinsics[0, 0, 0]),
                float(calibrated_intrinsics[0, 1, 1]),
            ],
            "intrinsics_per_view": calibrated_intrinsics.tolist(),
            "synthetic_fx_fy": [args.fx, args.fy],
            "camera_paths": camera_paths,
            "camera_motion": args.camera_motion,
            "aovs": ["LdrColor"],
            "annotator_device": f"cuda:{args.gpu_id}",
            "background_rgb": [0.0, 0.0, 0.0],
            "warmup_frames": args.warmup,
            "measure_frames": args.measure,
            "frame_times_ms": frame_ms,
            "ply_decode_ms": decode_ms,
            "renderer_create_ms": startup_ms,
            "stage_build_ms": stage_build_ms,
            "first_frame_ms": first_frame_ms,
            "process_memory_before_mib": before,
            "process_memory_after_warmup_mib": after_warmup,
            "process_memory_after_measure_mib": after_measure,
            "capture_output": capture_output,
            "sample_output": str(args.sample_output) if args.sample_output else None,
            "capture_shape": list(capture.shape),
            "output_mean_rgb8": capture.mean(axis=(0, 1, 2)).tolist(),
            "metrics": metrics,
            "runtime": {
                "python": platform.python_version(),
                "gpu_id": args.gpu_id,
                "pid": os.getpid(),
                "python_packages": {
                    distribution.metadata["Name"]: distribution.version
                    for distribution in importlib.metadata.distributions()
                },
            },
        }
        for annotator in annotators:
            annotator.detach()
        for product in products:
            product.destroy()
        # Isaac Sim's default fast shutdown exits the process inside close().
        # Persist results before that boundary, and preserve failure exit codes.
        write_result(args.output, result)
        exit_code = 0
        return result
    except Exception as error:
        traceback.print_exc()
        write_result(
            args.output,
            {
                "schema": SCHEMA_VERSION,
                "status": "failed",
                "engine": "isaacsim",
                "error": f"{type(error).__name__}: {error}",
                "asset": fingerprint,
                "camera_count": args.camera_count,
                "resolution": [args.width, args.height],
            },
        )
        raise
    finally:
        app.close(exit_code=exit_code)


def build_parser() -> argparse.ArgumentParser:
    """Build the common worker CLI plus Isaac Sim stage/runtime controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ply", type=Path, required=True)
    parser.add_argument("--relighting-rig", type=Path, required=True)
    parser.add_argument("--max-bounces", type=int, default=8)
    parser.add_argument("--capture-only", action="store_true")
    parser.add_argument(
        "--relighting-mdl",
        type=Path,
        default=ASSETS_DIR / "GardenSHDiffuse.mdl",
    )
    parser.add_argument(
        "--offline-extensions",
        action="store_true",
        default=os.environ.get("ISAACSIM_OFFLINE_EXTENSIONS") == "1",
        help="Require already installed Kit extensions without registry downloads",
    )
    parser.add_argument(
        "--experience",
        type=Path,
        required=True,
    )
    parser.add_argument("--camera-count", type=int, required=True)
    parser.add_argument(
        "--batch-api", choices=("tiled", "render-products"), default="render-products"
    )
    parser.add_argument("--camera-file", type=Path, required=True)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fx", type=float, default=600.0)
    parser.add_argument("--fy", type=float, default=600.0)
    parser.add_argument(
        "--camera-motion", choices=("static", "orbit"), default="static"
    )
    parser.add_argument("--capture-output", type=Path)
    parser.add_argument("--sample-output", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--measure", type=int, default=100)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--single-camera-mean-ms", type=float, default=0.0)
    return parser


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    run(arguments)
