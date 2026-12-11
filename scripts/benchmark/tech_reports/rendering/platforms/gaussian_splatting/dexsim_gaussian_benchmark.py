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

"""Benchmark DexSim splatting, hybrid-raytracing and raytrace camera batches."""

from __future__ import annotations

import argparse
import ctypes
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
from ...experiments.gaussian_splatting._gaussian_comparison_modes import (
    canonical_approach,
    load_relighting_rig,
    relighting_gaussian_pose,
    relighting_lights,
    relighting_case_profile,
    mesh_proxy_companion,
)
from ...experiments.gaussian_splatting._gaussian_relighting_scene import (
    animation_metadata,
    mesh_states,
)
from ._dexsim_scene_capture import (
    create_capture_scene,
    create_grouped_cameras,
    load_gaussian_instances,
    read_camera_layers,
)

from ...experiments.gaussian_splatting._gaussian_compare_common import (
    SCHEMA_VERSION,
    _read_ply_header,
    save_rgb_capture,
    cuda_device_identity,
    camera_matrices,
    asset_fingerprint,
    benchmark_camera_pose,
    load_camera_viewports,
    resolve_benchmark_asset,
    viewport_pose,
    process_gpu_memory_mib,
    summarize_frame_times,
    write_result,
)


class _DeviceCompletionBarrier:
    """Wait for device work without copying a render attachment."""

    def __init__(self, gpu_id: int) -> None:
        self._driver = ctypes.CDLL("libcuda.so.1")
        self._device = ctypes.c_int()
        self._context = ctypes.c_void_p()
        self._closed = False
        self._driver.cuInit.argtypes = [ctypes.c_uint]
        self._driver.cuInit.restype = ctypes.c_int
        self._driver.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        self._driver.cuDeviceGet.restype = ctypes.c_int
        self._driver.cuDevicePrimaryCtxRetain.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
        ]
        self._driver.cuDevicePrimaryCtxRetain.restype = ctypes.c_int
        self._driver.cuCtxSynchronize.argtypes = []
        self._driver.cuCtxSynchronize.restype = ctypes.c_int
        self._push = getattr(
            self._driver, "cuCtxPushCurrent_v2", self._driver.cuCtxPushCurrent
        )
        self._push.argtypes = [ctypes.c_void_p]
        self._push.restype = ctypes.c_int
        self._pop = getattr(
            self._driver, "cuCtxPopCurrent_v2", self._driver.cuCtxPopCurrent
        )
        self._pop.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self._pop.restype = ctypes.c_int
        self._release = getattr(
            self._driver,
            "cuDevicePrimaryCtxRelease_v2",
            self._driver.cuDevicePrimaryCtxRelease,
        )
        self._release.argtypes = [ctypes.c_int]
        self._release.restype = ctypes.c_int
        self._check(self._driver.cuInit(0), "cuInit")
        self._check(
            self._driver.cuDeviceGet(ctypes.byref(self._device), gpu_id),
            "cuDeviceGet",
        )
        self._check(
            self._driver.cuDevicePrimaryCtxRetain(
                ctypes.byref(self._context), self._device
            ),
            "cuDevicePrimaryCtxRetain",
        )

    @staticmethod
    def _check(error: int, operation: str) -> None:
        if int(error) != 0:
            raise RuntimeError(
                f"{operation} failed with device-driver error {int(error)}"
            )

    def __call__(self) -> None:
        self._check(self._push(self._context), "cuCtxPushCurrent")
        try:
            self._check(self._driver.cuCtxSynchronize(), "cuCtxSynchronize")
        finally:
            popped = ctypes.c_void_p()
            self._check(self._pop(ctypes.byref(popped)), "cuCtxPopCurrent")

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._check(self._release(self._device), "cuDevicePrimaryCtxRelease")


def _git_commit(root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _compressed_asset_metadata(
    path: Path, source_ply: Path, source_sha256: str
) -> dict[str, Any]:
    """Record the public source contract while leaving asset decoding to DexSim."""
    if path.stat().st_size == 0:
        raise ValueError("compressed asset is empty")
    _, count, dtype = _read_ply_header(source_ply)
    rest_count = sum(name.startswith("f_rest_") for name in dtype.names or ())
    degree = next(
        (value for value in range(4) if 3 * ((value + 1) ** 2 - 1) == rest_count),
        None,
    )
    if degree is None:
        raise ValueError("source PLY has an unsupported SH degree")
    return {
        "source_sha256": source_sha256,
        "gaussian_count": count,
        "sh_degree": degree,
        "lineage_verified": False,
        "validation": "Renderer validates encoded input; source count and SH degree are checked after loading",
    }


def _create_mesh_props(scene: Any, rig: dict[str, Any], arena_name: str) -> list[Any]:
    """Materialize the shared Garden props through their Scene owner."""
    from dexsim import spawn

    objects = []
    for state in mesh_states(rig, 0):
        spec = state["material"]
        material = spawn.MaterialDesc(
            spec["name"],
            color_space="linear",
            base_color=(*spec["base_color"], 1.0),
            metallic=float(spec.get("metallic", 0.0)),
            roughness=float(spec.get("roughness", 1.0)),
            transmission=float(spec.get("transmission", 0.0)),
            ior=float(spec.get("ior", 1.5)),
            thin_walled=spec.get("thin_walled"),
            emissive=(*spec.get("emission", (0.0, 0.0, 0.0)), 1.0),
            emission_intensity=float(spec.get("emission_intensity", 0.0)),
        )
        size = float(state["size"])
        geometry = (
            spawn.GeometryDesc.sphere(size)
            if state["shape"] == "sphere"
            else spawn.GeometryDesc.cube((size, size, size))
        )
        objects.append(
            scene.add_mesh_object(
                spawn.MeshObjectDesc(
                    state["name"],
                    pose=np.asarray(state["pose"], dtype=np.float32),
                    physics=None,
                    renders=[
                        spawn.RenderDesc.from_geometry(geometry, material=material)
                    ],
                ),
                arena_name=arena_name,
            )
        )
    return objects


def run(args: argparse.Namespace) -> Dict[str, Any]:
    if args.secondary_hit_limit is None:
        args.secondary_hit_limit = args.max_bounces
    relighting = args.approach != "splatting"
    quality_preset = getattr(args, "relighting_preset", "default") == "raytrace-quality"
    if quality_preset and args.approach != "raytrace":
        raise ValueError("raytrace-quality requires --approach raytrace")
    case_profile = None
    if relighting:
        case = (
            "dexsim-raytrace-quality"
            if quality_preset
            else f"dexsim-{args.approach}"
            + ("-indirect" if args.indirect_lighting else "")
        )
        case_profile = relighting_case_profile(case, args.max_bounces)
        if quality_preset:
            if args.spp != 1:
                raise ValueError("raytrace-quality retains the approved 1-SPP setting")
            args.max_bounces = case_profile["max_bounces"]
            args.primary_hit_limit = 0
            args.secondary_hit_limit = 0
            args.indirect_lighting = True
    indirect = bool(getattr(args, "indirect_lighting", False))
    if indirect and not relighting:
        raise ValueError("captured-SH splatting does not support indirect lighting")
    rt_mode = getattr(args, "rt_mode", None) or ("dlss-rr" if relighting else "raw")
    if quality_preset and rt_mode != "dlss-rr":
        raise ValueError(
            "raytrace-quality requires DLSS-RR with native-resolution DLAA"
        )
    if not relighting and rt_mode != "raw":
        raise ValueError("the splatting comparison requires raw render targets")
    rig_path = getattr(args, "relighting_rig", None)
    if relighting and (
        rig_path is None or args.lod is not None or args.compressed is not None
    ):
        raise ValueError(
            "relighting requires --relighting-rig and an uncompressed flat PLY"
        )
    rig = load_relighting_rig(rig_path) if relighting else None
    if relighting and (
        args.capture_rotation is not None or args.capture_location is not None
    ):
        raise ValueError(
            "set the relighting Gaussian pose in the shared rig, not per-worker capture overrides"
        )
    proxy_path = (
        mesh_proxy_companion(args.ply)
        if rig is not None
        and rig.get("gaussian_proxy") == "mesh-proxy"
        and args.approach == "hybrid-raytracing"
        else None
    )
    compressed_path = getattr(args, "compressed", None)
    if compressed_path is not None and args.lod is not None:
        raise ValueError(
            "compressed Gaussian assets are flat-only; --lod is incompatible"
        )
    source_asset = asset_fingerprint(args.ply)
    compression = (
        _compressed_asset_metadata(compressed_path, args.ply, source_asset["sha256"])
        if compressed_path is not None
        else None
    )
    loaded_asset = compressed_path if compressed_path is not None else args.ply

    import dexsim
    from dexsim import spawn

    engine_commit = getattr(dexsim, "__commit_id__", "")

    renderer_map = {
        "offlinert": dexsim.types.Renderer.OFFLINERT,
        "fastrt": dexsim.types.Renderer.FASTRT,
        "hybrid": dexsim.types.Renderer.HYBRID,
    }
    approach_map = {
        "splatting": "SPLATTING",
        "hybrid-raytracing": "HYBRID_RAY_TRACING",
        "raytrace": "RAY_TRACING",
    }
    if (
        args.camera_count <= 0
        or args.width <= 0
        or args.height <= 0
        or args.measure < 1
        or args.max_bounces < 1
        or args.spp < 1
        or args.primary_hit_limit < 0
        or args.secondary_hit_limit < 0
        or args.warmup < 0
    ):
        raise ValueError("camera count and resolution must be positive")

    config = dexsim.WorldConfig()
    config.open_windows = False
    config.gpu_id = args.gpu_id
    config.renderer = renderer_map[args.renderer]
    config.enable_render_profiler = False
    config.use_default_physics = False
    config.log_startup_info = False
    config.raytrace_config.spp = args.spp
    config.raytrace_config.max_bounces = args.max_bounces
    if case_profile is not None:
        config.raytrace_config.min_bounces = case_profile["min_bounces"]
    config.raytrace_config.render_iterations_per_frame = 1
    config.raytrace_config.jitter_primary_rays = quality_preset
    requested_srgb = relighting
    if getattr(args, "output_srgb", None) not in (None, requested_srgb):
        raise ValueError(
            "relighting requires sRGB=True; captured-SH splatting requires sRGB=False"
        )
    config.raytrace_config.output_srgb = requested_srgb
    selected_rt_mode = (
        dexsim.types.RTRenderMode.DLSS_RR
        if rt_mode == "dlss-rr"
        else dexsim.types.RTRenderMode.RAW
    )
    config.set_rt_render_modes(window=selected_rt_mode, offscreen=selected_rt_mode)
    if rt_mode == "dlss-rr":
        config.dlss_config.dlss_quality = (
            5  # DLAA, matching IsaacSim's native-resolution RR.
        )
        config.dlss_config.tiled_overscan_pixels = 0
        config.dlss_config.tiled_gutter_pixels = 0
    config.gaussian_config.enabled = True
    config.gaussian_config.approach = getattr(
        dexsim.GaussianRenderApproach, approach_map[args.approach]
    )
    config.gaussian_config.shading_mode = (
        dexsim.GaussianShadingMode.APPROXIMATE_LAMBERT
        if relighting
        else dexsim.GaussianShadingMode.CAPTURED_SH
    )
    config.gaussian_config.indirect_lighting_enabled = indirect
    if case_profile is not None:
        for field, value in case_profile["gaussian_settings"].items():
            setattr(config.gaussian_config, field, value)
    if args.approach == "raytrace":
        # The selected policy matches the secondary coverage limit to the path
        # budget. This is a Gaussian hit count, not a ray-bounce count.
        config.gaussian_config.use_trace_threshold = not quality_preset
        config.gaussian_config.num_primary_bounce = args.primary_hit_limit
        config.gaussian_config.num_secondary_bounce = args.secondary_hit_limit
        config.gaussian_config.split_glass_paths = True
    if relighting:
        config.gaussian_config.relighting_intensity = 1.0
        config.gaussian_config.relighting_ambient = rig.get("gaussian_ambient", 0.0)
        config.gaussian_config.relighting_blend = 1.0
        config.gaussian_config.use_normal_confidence = False
    if args.lod is not None:
        config.gaussian_config.lod_mode = dexsim.GaussianLodMode.DYNAMIC_HIERARCHY
        config.gaussian_config.lod_target_pixel_size = args.lod_target_px
        config.gaussian_config.lod_max_nodes_per_camera = args.lod_max_gaussians
    config.gaussian_config.workspace_slot_count = 1
    config.gaussian_config.workspace_memory_budget_mb = args.memory_budget_mb
    config.postprocess_config.tone_mapping_enabled = relighting
    if relighting:
        config.postprocess_config.tone_mapping_type = dexsim.types.ToneMappingType.ACES
    config.postprocess_config.tone_mapping_exposure = 1.0

    process_memory_before = process_gpu_memory_mib(args.gpu_id)
    world_started = time.perf_counter()
    world = dexsim.World(config)
    native_config = dexsim.get_world_config()
    if (
        native_config.raytrace_config.spp != args.spp
        or native_config.raytrace_config.max_bounces != args.max_bounces
    ):
        raise RuntimeError(
            "effective ray sampling/bounce budget differs from the requested capture"
        )
    world_output_srgb = bool(dexsim.get_world_config().raytrace_config.output_srgb)
    world.set_manual_update(True)
    world.set_delta_time(1.0 / 60.0)
    world.enable_physics(False)
    world_create_ms = (time.perf_counter() - world_started) * 1000.0
    scene = None
    arenas: list[str] = []
    splats: list[Any] = []
    cameras: list[Any] = []
    camera_group = None
    synchronize = None
    lights: list[Any] = []
    mesh_groups: list[list[Any]] = []
    initial_mesh_poses: list[Any] = []
    initial_capture_output = None
    initial_sample_output = None
    initial_camera_output_srgb = []

    try:
        if relighting:
            if world_output_srgb is not requested_srgb:
                raise RuntimeError(
                    "relighting capture requires the requested sRGB output gate"
                )
            pipeline = world.get_rt_pipeline_state()
            effective = world.get_gaussian_effective_config()
            if pipeline["effective"]["offscreen"] != selected_rt_mode:
                raise RuntimeError(
                    "requested offscreen reconstruction is unavailable; fallback is not a valid comparison"
                )
            normalized = effective["normalized"]
            if (
                normalized["approach"] != config.gaussian_config.approach
                or normalized["shading_mode"]
                != dexsim.GaussianShadingMode.APPROXIMATE_LAMBERT
                or normalized.get("indirect_lighting_enabled") is not indirect
            ):
                raise RuntimeError(
                    "effective Gaussian relighting configuration differs from the requested case"
                )
            if args.approach == "raytrace" and (
                normalized.get("num_primary_bounce") != args.primary_hit_limit
                or normalized.get("num_secondary_bounce") != args.secondary_hit_limit
            ):
                raise RuntimeError(
                    "effective Gaussian hit limits differ from the requested capture"
                )
            if quality_preset and (
                normalized.get("proxy_min_opacity") != 0.0
                or normalized.get("use_trace_threshold") is not False
                or normalized.get("use_shadow_threshold") is not False
                or normalized.get("use_normal_confidence") is not False
                or normalized.get("split_glass_paths") is not True
            ):
                raise RuntimeError(
                    "effective Gaussian settings differ from raytrace-quality"
                )
            if (
                native_config.postprocess_config.tone_mapping_type
                != dexsim.types.ToneMappingType.ACES
            ):
                raise RuntimeError(
                    "DexSim relighting requires native ACES tone mapping"
                )
            if (
                rt_mode == "dlss-rr"
                and not effective["effective"]["joint_gaussian_dlss_rr_reconstruction"]
            ):
                raise RuntimeError(
                    "joint Gaussian DLSS Ray Reconstruction is unavailable"
                )
        scene, arenas = create_capture_scene(
            world, 1 if relighting else args.camera_count
        )
        if rig is not None:
            descriptors = []
            for index, spec in enumerate(relighting_lights(rig, engine="dexsim")):
                pose = np.eye(4, dtype=np.float32)
                pose[:3, 3] = spec["position"]
                descriptors.append(
                    spawn.LightDesc(
                        f"relighting_{index}",
                        pose=pose,
                        light_type="POINT",
                        color=tuple(spec["color"]),
                        intensity=spec["intensity"],
                        shadow=True,
                    )
                )
            lights = list(scene.add_lights(descriptors))
            mesh_groups = [_create_mesh_props(scene, rig, name) for name in arenas]
        load_started = time.perf_counter()
        rotation = (
            rig.get("gaussian_rotation_deg", [0.0, 0.0, 0.0])
            if rig is not None
            else args.capture_rotation
            or ((0.0, 0.0, 0.0) if args.camera_file else (-90.0, 0.0, 0.0))
        )
        location = (
            rig.get("gaussian_location", [0.0, 0.0, 0.0])
            if rig is not None
            else args.capture_location or (0.0, 0.0, 0.0)
        )
        asset_pose = np.asarray(
            relighting_gaussian_pose(
                {
                    "gaussian_rotation_deg": rotation,
                    "gaussian_location": location,
                }
            ),
            dtype=np.float32,
        )
        source = load_gaussian_instances(
            scene,
            arenas[:1],
            loaded_asset,
            asset_pose,
            lod_path=args.lod,
        )[0]
        if compression is not None and (
            int(source.source_splat_count) != compression["gaussian_count"]
            or int(source.sh_degree) != compression["sh_degree"]
        ):
            raise RuntimeError(
                "loaded compressed asset count/SH degree differs from source PLY"
            )
        splats.append(source)
        resource_id = source.get_resource_id()
        source_load_ms = (time.perf_counter() - load_started) * 1000.0
        clone_started = time.perf_counter()
        for index, arena in enumerate(arenas[1:], start=1):
            clone = scene.clone_gaussian_splat(
                source.path,
                new_name=f"gaussian_compare_clone_{index:03d}",
                arena_name=arena,
            )
            if clone is None:
                raise RuntimeError(f"failed to clone Gaussian instance {index}")
            if clone.get_resource_id() != resource_id:
                raise RuntimeError("Gaussian clone duplicated immutable residency")
            clone.set_world_pose(asset_pose)
            splats.append(clone)
        clone_setup_ms = (time.perf_counter() - clone_started) * 1000.0
        asset_load_ms = (time.perf_counter() - load_started) * 1000.0
        process_memory_after_load = process_gpu_memory_mib(args.gpu_id)

        view_flags = (
            dexsim.render.ViewFlags.ALL | dexsim.render.ViewFlags.POSITION
            if args.aovs == "all"
            else dexsim.render.ViewFlags.COLOR
        )
        viewports = (
            load_camera_viewports(args.camera_file, args.camera_count)
            if args.camera_file is not None
            else None
        )
        capture_pose = (
            np.eye(4, dtype=np.float32)
            if relighting
            else np.asarray(source.get_world_pose(), dtype=np.float32)
        )
        camera_descs = []
        for index in range(args.camera_count):
            intrinsic = np.array(
                [
                    [args.fx, 0, args.width * 0.5],
                    [0, args.fy, args.height * 0.5],
                    [0, 0, 1],
                ],
                dtype=np.float32,
            )
            pose = np.eye(4, dtype=np.float32)
            near, far = 0.01, 100.0
            if viewports is not None:
                viewport = viewports[index]
                source_width, source_height = viewport["image_resolution"]
                focal_px = (
                    source_width * viewport["lens_mm"] / viewport["sensor_width_mm"]
                )
                intrinsic[0, 0] = focal_px * args.width / source_width
                intrinsic[1, 1] = focal_px * args.height / source_height
                pose = np.asarray(capture_pose @ viewport["pose"], dtype=np.float32)
                near, far = viewport["clip_start"], viewport["clip_end"]
            camera_descs.append(
                spawn.CameraDesc(
                    f"gaussian_compare_camera_{index:03d}",
                    pose=pose,
                    width=args.width,
                    height=args.height,
                    headless=True,
                    view_flags=view_flags,
                    intrinsic=intrinsic,
                    near=near,
                    far=far,
                )
            )
        camera_group, cameras = create_grouped_cameras(
            scene,
            camera_descs,
            [arenas[0]] * args.camera_count if relighting else arenas,
        )
        for camera in cameras:
            initial_camera_output_srgb.append(
                bool(camera.get_postprocessing_enable("OutputSRGB"))
            )
            camera.enable_postprocessing(requested_srgb, "OutputSRGB")

        camera_output_srgb = [
            bool(camera.get_postprocessing_enable("OutputSRGB")) for camera in cameras
        ]
        if any(value is not requested_srgb for value in camera_output_srgb):
            raise RuntimeError(
                "every CameraGroup must use the requested sRGB output gate"
            )
        effective_output_srgb = requested_srgb

        def update_cameras(frame_index: int) -> None:
            if rig is not None and mesh_groups:
                states = mesh_states(rig, frame_index)
                for meshes in mesh_groups:
                    for obj, state in zip(meshes, states):
                        obj.set_world_pose(np.asarray(state["pose"], dtype=np.float32))
            if viewports is not None:
                if args.camera_motion == "dolly":
                    for camera, view in zip(cameras, viewports):
                        camera.set_world_pose(
                            np.asarray(
                                capture_pose
                                @ viewport_pose(view, frame_index, "dolly"),
                                dtype=np.float32,
                            )
                        )
                elif args.camera_motion != "static":
                    raise ValueError("saved viewports support static or dolly motion")
                return
            for index, camera in enumerate(cameras):
                eye, target, up = benchmark_camera_pose(
                    index,
                    args.camera_count,
                    frame_index,
                    args.camera_motion,
                )
                camera.look_at(eye.tolist(), target.tolist(), up.tolist())

        synchronize = _DeviceCompletionBarrier(args.gpu_id)
        group_ids = [camera_group.get_group_id()]
        update_cameras(0)
        first_started = time.perf_counter()
        world.render_camera_group(group_ids)
        synchronize()
        first_frame_ms = (time.perf_counter() - first_started) * 1000.0
        for frame in range(args.warmup):
            update_cameras(frame + 1)
            world.render_camera_group(group_ids)
            synchronize()
        if mesh_groups and mesh_groups[0]:
            initial_mesh_poses = [
                np.asarray(obj.get_world_pose()).tolist() for obj in mesh_groups[0]
            ]
            if args.capture_output is not None:
                initial_rgb = np.ascontiguousarray(read_camera_layers(cameras)[..., :3])
                initial_capture_output = save_rgb_capture(
                    args.capture_output.with_name(
                        args.capture_output.stem + "_initial.npy"
                    ),
                    initial_rgb,
                )
                if args.sample_output is not None:
                    from PIL import Image

                    initial_path = args.sample_output.with_name(
                        args.sample_output.stem + "_initial.png"
                    )
                    initial_path.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(initial_rgb[0]).save(initial_path)
                    initial_sample_output = str(initial_path.resolve())

        process_memory_after_warmup = process_gpu_memory_mib(args.gpu_id)

        frame_ms = []
        for frame in range(args.measure):
            synchronize()
            started_ns = time.perf_counter_ns() if not args.capture_only else 0
            update_cameras(args.warmup + frame + 1)
            world.render_camera_group(group_ids)
            synchronize()
            if not args.capture_only:
                frame_ms.append((time.perf_counter_ns() - started_ns) / 1.0e6)

        process_memory_after_measure = process_gpu_memory_mib(args.gpu_id)
        mesh_motion = (
            animation_metadata(
                rig,
                args.warmup + args.measure,
                initial_mesh_poses,
                [np.asarray(obj.get_world_pose()).tolist() for obj in mesh_groups[0]],
                initial_frame=args.warmup,
            )
            if rig is not None and mesh_groups and mesh_groups[0]
            else {"enabled": False, "props_per_scene": 0}
        )
        batch = read_camera_layers(cameras)
        expected = (args.camera_count, args.height, args.width, 4)
        if batch.shape != expected:
            raise RuntimeError(
                f"incomplete RGB batch: {batch.shape}, expected {expected}"
            )
        capture_output = save_rgb_capture(
            args.capture_output, np.ascontiguousarray(batch[..., :3])
        )
        # Export the first layer of the exact batch used for PSNR. A separate
        # per-camera readback can refer to a different camera target/frame.
        color_sample = np.ascontiguousarray(batch[0, ..., :3])
        output_mean = float(color_sample.mean())
        output_nonzero_fraction = float(
            np.count_nonzero(color_sample) / color_sample.size
        )
        sample_output = None
        if args.sample_output is not None:
            from PIL import Image

            sample_output = str(args.sample_output.resolve())
            args.sample_output.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(color_sample).save(args.sample_output)
        del color_sample, batch
        metrics = (
            {}
            if args.capture_only
            else summarize_frame_times(
                frame_ms,
                camera_count=args.camera_count,
                width=args.width,
                height=args.height,
                gaussian_count=int(source.source_splat_count),
                single_camera_mean_ms=args.single_camera_mean_ms,
            )
        )
        metrics.update(
            {
                "output_mean_rgba8": output_mean,
                "output_nonzero_fraction": output_nonzero_fraction,
            }
        )
        if args.aovs == "all":
            depth = read_camera_layers(cameras, "get_depth_map")
            mask = read_camera_layers(cameras, "get_visible_mask")
            normal = read_camera_layers(cameras, "get_normal_map")
            position = read_camera_layers(cameras, "get_position_map")
            expected_layers = args.camera_count
            for name, value in (
                ("depth", depth),
                ("mask", mask),
                ("normal", normal),
                ("position", position),
            ):
                if value.shape[0] != expected_layers:
                    raise RuntimeError(
                        f"{name} AOV returned {value.shape[0]} layers, "
                        f"expected {expected_layers}"
                    )
            finite_positive_depth = np.isfinite(depth) & (depth > 0.0)
            if not np.any(finite_positive_depth):
                raise RuntimeError("full-AOV benchmark produced no valid depth")
            identified = mask != 0
            metrics.update(
                {
                    "depth_valid_fraction": float(
                        np.count_nonzero(finite_positive_depth) / depth.size
                    ),
                    "mask_nonzero_fraction": float(
                        np.count_nonzero(identified) / mask.size
                    ),
                    "normal_finite_fraction": float(
                        np.count_nonzero(np.isfinite(normal)) / normal.size
                    ),
                    "position_finite_fraction": float(
                        np.count_nonzero(np.isfinite(position)) / position.size
                    ),
                }
            )
            del position, normal, mask, depth
        tier = (
            ("indirect-relighting" if indirect else "direct-relighting")
            if relighting
            else "pure-raster"
        )
        _, calibrated_intrinsics = camera_matrices(
            args.camera_count,
            args.width,
            args.height,
            fx=args.fx,
            fy=args.fy,
            camera_file=args.camera_file,
        )
        root = Path(__file__).resolve().parent
        return {
            "schema": SCHEMA_VERSION,
            "status": "ok",
            "engine": "dexsim",
            "engine_version": str(getattr(dexsim, "__version__", "unknown")),
            "engine_commit": engine_commit or _git_commit(root),
            "benchmark_source_commit": _git_commit(root),
            "comparison_tier": tier,
            "comparison": "relighting" if relighting else "splatting",
            "capture_only": args.capture_only,
            "render_preset": getattr(args, "relighting_preset", "default"),
            "jitter_primary_rays": native_config.raytrace_config.jitter_primary_rays,
            "path_budgets": {
                "min_bounces": native_config.raytrace_config.min_bounces,
                "max_bounces": args.max_bounces,
                "samples_per_pixel": args.spp,
            },
            "gaussian_quality_settings": (
                {
                    field: normalized[field]
                    for field in case_profile["gaussian_settings"]
                }
                if case_profile is not None
                else None
            ),
            "gaussian_hit_limits": {
                "primary": (
                    args.primary_hit_limit if args.approach == "raytrace" else None
                ),
                "secondary": (
                    args.secondary_hit_limit if args.approach == "raytrace" else None
                ),
                "zero_means": "unlimited Gaussian coverage per ray segment",
            },
            "tone_mapping": {
                "enabled": relighting,
                "operator": "aces" if relighting else None,
                "exposure": 1.0,
            },
            "scene_count": len(arenas),
            "gaussian_instance_count": len(splats),
            "batch_scene_layout": "shared-scene" if relighting else "replicated-arenas",
            "indirect_lighting_enabled": indirect,
            "gs_shadow_on_gs": relighting,
            "shadow_policy": "requested enabled; native Gaussian and mesh/light shadows",
            "light_shadows_enabled": relighting,
            "point_light_count": len(lights),
            "relighting_lights": (
                [
                    dict(spec, shadows_enabled=True)
                    for spec in relighting_lights(rig, engine="dexsim")
                ]
                if relighting
                else None
            ),
            "relighting_rig": (
                asset_fingerprint(rig_path) if rig_path and relighting else None
            ),
            "gaussian_pose": relighting_gaussian_pose(rig) if rig is not None else None,
            "gaussian_proxy": (
                asset_fingerprint(proxy_path) if proxy_path is not None else None
            ),
            "secondary_geometry": (
                "mesh-proxy"
                if proxy_path is not None
                else "native-gaussians" if relighting else None
            ),
            "shading_mode": "approximate-lambert" if relighting else "captured-sh",
            "relighting_settings": (
                {
                    "ambient": rig.get("gaussian_ambient", 0.0),
                    "ambient_model": "constant SH0-albedo fill; not traced GI",
                    "blend": 1.0,
                    "intensity": 1.0,
                }
                if relighting
                else None
            ),
            "renderer": args.renderer,
            "render_mode": selected_rt_mode.name,
            "reconstruction_mode": selected_rt_mode.name,
            "reconstruction": (
                "native-resolution DLAA with DLSS Ray Reconstruction"
                if rt_mode == "dlss-rr"
                else "raw; no reconstruction"
            ),
            "dlss_quality": "dlaa" if rt_mode == "dlss-rr" else None,
            "output_srgb": effective_output_srgb,
            "world_output_srgb": world_output_srgb,
            "camera_output_srgb": camera_output_srgb,
            "initial_camera_output_srgb": initial_camera_output_srgb,
            "output_color_space": (
                "sRGB" if relighting else "captured RGB numeric values"
            ),
            "output_transfer": (
                "linear-to-srgb" if effective_output_srgb else "identity"
            ),
            "mesh_animation": mesh_motion,
            "initial_capture_output": initial_capture_output,
            "initial_sample_output": initial_sample_output,
            "approach": args.approach,
            "lod_sidecar": str(args.lod) if args.lod is not None else None,
            "timing_boundary": (
                "unmeasured quality rendering"
                if args.capture_only
                else "camera and mesh-pose update, render_camera_group, and synchronized device completion"
            ),
            "asset": source_asset,
            "compressed_asset": (
                asset_fingerprint(compressed_path) if compressed_path else None
            ),
            "compression": compression,
            "gaussian_count": int(source.source_splat_count),
            "source_splat_count": int(source.source_splat_count),
            "sh_degree": int(source.sh_degree),
            "camera_file": (
                asset_fingerprint(args.camera_file) if args.camera_file else None
            ),
            "lod_asset": asset_fingerprint(args.lod) if args.lod else None,
            "lod_target_px": args.lod_target_px,
            "lod_max_gaussians": args.lod_max_gaussians,
            "capture_output": capture_output,
            "frame_times_ms": frame_ms,
            "gpu": cuda_device_identity(args.gpu_id),
            "camera_count": args.camera_count,
            "resolution": [args.width, args.height],
            "fx_fy": [
                float(calibrated_intrinsics[0, 0, 0]),
                float(calibrated_intrinsics[0, 1, 1]),
            ],
            "intrinsics_per_view": calibrated_intrinsics.tolist(),
            "synthetic_fx_fy": [args.fx, args.fy],
            "camera_motion": args.camera_motion,
            "aovs": (
                ["color", "depth", "mask", "normal", "position"]
                if args.aovs == "all"
                else ["color"]
            ),
            "warmup_frames": args.warmup,
            "measure_frames": args.measure,
            "world_create_ms": world_create_ms,
            "source_load_ms": source_load_ms,
            "clone_setup_ms": clone_setup_ms,
            # Kept for result-schema compatibility: source load plus creation
            # of all shared-resource Gaussian instances.
            "asset_load_ms": asset_load_ms,
            "first_frame_ms": first_frame_ms,
            "process_memory_before_mib": process_memory_before,
            "process_memory_after_load_mib": process_memory_after_load,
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
        if scene is not None:
            scene.close()
        mesh_groups.clear()
        cameras.clear()
        lights.clear()
        splats.clear()
        arenas.clear()
        camera_group = None
        del world
        if synchronize is not None:
            synchronize.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ply", type=Path)
    source.add_argument(
        "--asset",
        help="Manifest ID, PLY path, or directory (scene.sh0.ply before scene.ply)",
    )
    parser.add_argument("--asset-manifest", type=Path)
    parser.add_argument("--asset-root", type=Path)
    representation = parser.add_mutually_exclusive_group()
    representation.add_argument(
        "--lod", type=Path, help="Prebuilt .dgslod sidecar for dynamic HLOD"
    )
    representation.add_argument(
        "--compressed",
        type=Path,
        help="Flat offline .gsq asset derived from the unchanged --ply source",
    )
    parser.add_argument("--camera-count", type=int, required=True)
    parser.add_argument(
        "--renderer", choices=("offlinert", "fastrt", "hybrid"), default="offlinert"
    )
    parser.add_argument(
        "--approach",
        type=canonical_approach,
        choices=("splatting", "hybrid-raytracing", "raytrace"),
        default="splatting",
    )
    parser.add_argument("--relighting-rig", type=Path)
    parser.add_argument(
        "--relighting-preset",
        choices=("default", "raytrace-quality"),
        default="default",
        help="raytrace-quality: GI on, 16 bounces, unlimited GS coverage, no GI opacity cutoff",
    )
    parser.add_argument("--max-bounces", type=int, default=8)
    parser.add_argument(
        "--spp",
        type=int,
        default=1,
        help="Benchmark default 1; higher values are diagnostic overrides",
    )
    parser.add_argument("--primary-hit-limit", type=int, default=0)
    parser.add_argument(
        "--secondary-hit-limit",
        type=int,
        default=None,
        help="Raytrace Gaussian coverage limit; default matches --max-bounces; 0 is unlimited",
    )
    parser.add_argument("--capture-only", action="store_true")
    parser.add_argument(
        "--indirect-lighting", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "--output-srgb",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Uniform output gate: relighting requires sRGB=True; splatting requires False",
    )
    parser.add_argument(
        "--rt-mode",
        choices=("raw", "dlss-rr"),
        help="Default: DLSS-RR with DLAA for relighting; RAW for splatting",
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fx", type=float, default=600.0)
    parser.add_argument("--fy", type=float, default=600.0)
    parser.add_argument("--warmup", type=int, default=64)
    parser.add_argument("--measure", type=int, default=100)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument(
        "--camera-motion", choices=("static", "orbit", "dolly"), default="static"
    )
    parser.add_argument(
        "--camera-file",
        type=Path,
        default=None,
        help="Saved viewport JSON supplied by the Bash launcher; use "
        "--no-camera-file explicitly for synthetic cameras.",
    )
    parser.add_argument(
        "--no-camera-file",
        action="store_true",
        help="Use the synthetic camera path instead of the saved viewport JSON.",
    )
    parser.add_argument(
        "--capture-rotation",
        type=float,
        nargs=3,
        default=None,
        metavar=("X_DEG", "Y_DEG", "Z_DEG"),
    )
    parser.add_argument(
        "--capture-location",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "Z"),
    )
    parser.add_argument("--aovs", choices=("color", "all"), default="color")
    parser.add_argument(
        "--memory-budget-mb",
        type=int,
        default=0,
        help="Optional renderer memory budget in MiB; zero uses its default",
    )
    parser.add_argument("--profile-stages", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--single-camera-mean-ms", type=float, default=0.0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sample-output", type=Path)
    parser.add_argument("--capture-output", type=Path)
    parser.add_argument("--lod-target-px", type=float, default=1.0)
    parser.add_argument(
        "--lod-max-gaussians",
        type=int,
        default=0,
        help="Per-camera hierarchy frontier node cap; zero uses the native automatic cap",
    )
    return parser


def _resolve_input_arguments(args: argparse.Namespace) -> None:
    """Resolve asset selection and reject unrelated implicit camera poses."""
    if args.asset is not None:
        if args.asset_manifest is None or args.asset_root is None:
            raise ValueError(
                "--asset requires --asset-manifest and --asset-root from the launcher"
            )
        args.ply = resolve_benchmark_asset(
            args.asset, manifest_path=args.asset_manifest, assets_root=args.asset_root
        )
    if args.camera_file is not None and args.no_camera_file:
        raise ValueError("--camera-file and --no-camera-file are mutually exclusive")
    if args.no_camera_file:
        args.camera_file = None
    elif args.camera_file is None:
        raise ValueError(
            "an explicit --camera-file or --no-camera-file is required from the launcher"
        )


if __name__ == "__main__":
    parser = build_parser()
    arguments = parser.parse_args()
    try:
        _resolve_input_arguments(arguments)
    except ValueError as error:
        parser.error(str(error))
    write_result(arguments.output, run(arguments))
