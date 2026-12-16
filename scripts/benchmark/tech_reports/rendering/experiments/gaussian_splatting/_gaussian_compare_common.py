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

"""Shared contracts and metrics for the cross-renderer 3DGS benchmark.

The benchmark deliberately separates splatting rendering from relighting
workloads.  A result is comparable only when the asset,
camera matrices, resolution, AOV set, motion profile, and timing boundary are
identical.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence

import numpy as np

SCHEMA_VERSION = "dexsim-3dgs-renderer-comparison/v1"
DEFAULT_EYE_WORLD = (0.0, -4.6, 1.55)
DEFAULT_TARGET_WORLD = (0.0, 0.75, 1.15)
DEFAULT_UP_WORLD = (0.0, 0.0, 1.0)
DEFAULT_FX = 600.0
DEFAULT_FY = 600.0


def resolve_benchmark_asset(
    selection: str | Path,
    *,
    manifest_path: Path,
    assets_root: Path,
    require_existing: bool = True,
) -> Path:
    """Resolve a manifest ID, PLY path, or scene directory.

    Args:
        selection: Exact manifest asset ID, explicit PLY, or directory. A
            directory prefers ``scene.sh0.ply``, then ``scene.ply``, otherwise
            it must contain exactly one immediate PLY file.
        manifest_path: Inventory supplied by the Bash launcher.
        assets_root: Root for ordinary inventory paths supplied by the Bash launcher.
            Relighting entries use the existing ``BENCH_RELIGHTING_PLY`` location.
        require_existing: Require the file to exist after resolving its name.

    Returns:
        Absolute path to the selected PLY, without reading its large payload.

    Raises:
        ValueError: The selection is missing, ambiguous, or is not a PLY.
    """
    manifest = manifest_path.expanduser().resolve()
    root = assets_root.expanduser().resolve()
    entries = json.loads(manifest.read_text(encoding="utf-8"))["assets"]
    matches = [entry for entry in entries if entry["id"] == str(selection)]
    if len(matches) > 1:
        raise ValueError(f"duplicate asset ID in {manifest}: {selection}")
    if matches:
        entry = matches[0]
        store = entry.get("store", "assets")
        if store == "relighting":
            relighting_ply = Path(
                os.environ.get(
                    "BENCH_RELIGHTING_PLY",
                    str(root / "Garden" / "garden_normals.ply"),
                )
            ).expanduser()
            candidate = (
                Path(str(relighting_ply) + ".gsmesh")
                if str(entry["path"]).endswith(".gsmesh")
                else relighting_ply
            )
        elif store == "assets":
            candidate = root / entry["path"]
        else:
            raise ValueError(f"unsupported asset store: {store}")
    else:
        candidate = Path(selection).expanduser()
    if candidate.is_dir():
        preferred = next(
            (
                candidate / name
                for name in ("scene.sh0.ply", "scene.ply")
                if (candidate / name).is_file()
            ),
            None,
        )
        if preferred is not None:
            candidate = preferred
        else:
            files = sorted(
                path
                for path in candidate.iterdir()
                if path.is_file() and path.suffix.lower() == ".ply"
            )
            if len(files) != 1:
                detail = "ambiguous PLY files" if files else "no PLY files"
                raise ValueError(
                    f"{detail} in asset directory {candidate}; select an explicit "
                    ".ply path or provide scene.sh0.ply / scene.ply"
                )
            candidate = files[0]
    if candidate.suffix.lower() != ".ply":
        if matches:
            raise ValueError(
                f"asset ID {selection!r} does not select a PLY: {candidate}"
            )
        raise ValueError(
            f"unknown asset ID or invalid asset path {selection!r}; use an exact "
            "assets_manifest.json ID, a .ply file, or a scene directory"
        )
    if require_existing and not candidate.is_file():
        raise ValueError(f"asset PLY not found: {candidate}")
    return candidate.absolute()


def is_dexshop_asset(path: Path, *, manifest_path: Path, assets_root: Path) -> bool:
    """Return whether a PLY has a registered DexShop path for default cameras.

    Args:
        path: Selected source PLY.
        manifest_path: Inventory supplied by the Bash launcher.
        assets_root: Root for ordinary inventory paths supplied by the Bash launcher.
            Relighting entries use the existing ``BENCH_RELIGHTING_PLY`` location.

    Returns:
        Whether the exact resolved path belongs to the manifest's DexShop group.
    """
    entries = json.loads(manifest_path.expanduser().read_text(encoding="utf-8"))[
        "assets"
    ]
    root = assets_root.expanduser().resolve()
    resolved = path.expanduser().resolve()
    return any(
        entry.get("group") == "dexshop3"
        and Path(entry["path"]).suffix.lower() == ".ply"
        and resolved == (root / entry["path"]).resolve()
        for entry in entries
    )


_PLY_SCALAR_DTYPES = {
    "char": "i1",
    "uchar": "u1",
    "int8": "i1",
    "uint8": "u1",
    "short": "<i2",
    "ushort": "<u2",
    "int16": "<i2",
    "uint16": "<u2",
    "int": "<i4",
    "uint": "<u4",
    "int32": "<i4",
    "uint32": "<u4",
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
}


@dataclass(frozen=True)
class GaussianPly:
    """Activated Gaussian arrays loaded from a standard 3DGS PLY."""

    means: np.ndarray
    quats_wxyz: np.ndarray
    scales: np.ndarray
    opacities: np.ndarray
    sh_coefficients: np.ndarray
    sh_degree: int
    vertex_count: int


def _quat_wxyz_to_matrix(quaternion: Sequence[float]) -> np.ndarray:
    """Convert a Blender-style wxyz unit quaternion to a 3x3 matrix."""
    w, x, y, z = (float(value) for value in quaternion)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if not math.isfinite(norm) or norm <= 1.0e-8:
        raise ValueError("viewport quaternion must be finite and non-zero")
    w, x, y, z = (value / norm for value in (w, x, y, z))
    return np.asarray(
        (
            (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
            (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
            (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
        ),
        dtype=np.float32,
    )


def load_camera_viewports(path: Path, count: int) -> list[dict[str, Any]]:
    """Load the exported Blender camera poses used by the DexShop capture."""
    document = json.loads(path.expanduser().read_text(encoding="utf-8"))
    entries = document["cameras"]
    if not 1 <= count <= len(entries):
        raise ValueError(f"camera count must be in [1, {len(entries)}] for {path}")
    model = document["camera_model"]
    viewports: list[dict[str, Any]] = []
    for entry in entries[:count]:
        if entry.get("quaternion_order", model["quaternion_order"]) != "wxyz":
            raise ValueError("viewport rotations must use wxyz quaternions")
        position = np.asarray(entry["position"], dtype=np.float32)
        quaternion = np.asarray(entry["rotation_quaternion"], dtype=np.float32)
        if position.shape != (3,) or quaternion.shape != (4,):
            raise ValueError(f"invalid viewport pose for {entry.get('name')!r}")
        pose = np.eye(4, dtype=np.float32)
        pose[:3, :3] = _quat_wxyz_to_matrix(quaternion)
        pose[:3, 3] = position
        viewports.append(
            {
                **entry,
                "pose": pose,
                "lens_mm": float(entry.get("lens_mm", model["lens_mm"])),
                "sensor_width_mm": float(
                    entry.get("sensor_width_mm", model["sensor_width_mm"])
                ),
                "clip_start": float(entry.get("clip_start", model["clip_start_m"])),
                "clip_end": float(entry.get("clip_end", model["clip_end_m"])),
                "image_resolution": tuple(
                    entry.get("image_resolution", document["image_resolution"])
                ),
            }
        )
    return viewports


def viewport_pose(
    viewport: Mapping[str, Any], frame_index: int = 0, motion: str = "static"
) -> np.ndarray:
    """Return a deterministic capture-space pose, optionally dollying 0.8 m."""
    pose = np.asarray(viewport["pose"], dtype=np.float32).copy()
    if motion == "dolly":
        pose[:3, 3] += -pose[:3, 2] * (0.8 * math.sin(2 * math.pi * frame_index / 120))
    elif motion != "static":
        raise ValueError("saved viewports support static or dolly motion")
    return pose


def viewport_camera_matrices(
    viewports: Sequence[Mapping[str, Any]],
    width: int,
    height: int,
    frame_index: int = 0,
    motion: str = "static",
) -> tuple[np.ndarray, np.ndarray]:
    """Return OpenCV/gsplat view matrices and scaled intrinsics."""
    views: list[np.ndarray] = []
    intrinsics: list[np.ndarray] = []
    # Blender camera axes are +X right, +Y up, -Z forward. gsplat uses
    # +X right, +Y down, +Z forward.
    axis_conversion = np.diag((1.0, -1.0, -1.0)).astype(np.float32)
    for viewport in viewports:
        camera_to_world = viewport_pose(viewport, frame_index, motion)
        camera_to_world[:3, :3] = camera_to_world[:3, :3] @ axis_conversion
        views.append(np.linalg.inv(camera_to_world).astype(np.float32))
        source_width, source_height = viewport["image_resolution"]
        focal_px = source_width * viewport["lens_mm"] / viewport["sensor_width_mm"]
        intrinsics.append(
            np.asarray(
                (
                    (focal_px * width / source_width, 0.0, width * 0.5),
                    (0.0, focal_px * height / source_height, height * 0.5),
                    (0.0, 0.0, 1.0),
                ),
                dtype=np.float32,
            )
        )
    return np.stack(views), np.stack(intrinsics)


def _read_ply_header(path: Path) -> tuple[int, int, np.dtype]:
    properties: list[tuple[str, str]] = []
    vertex_count: int | None = None
    in_vertices = False
    with path.open("rb") as stream:
        if stream.readline().strip() != b"ply":
            raise ValueError(f"not a PLY file: {path}")
        while True:
            raw = stream.readline()
            if not raw:
                raise ValueError(f"PLY header has no end_header: {path}")
            line = raw.decode("ascii", errors="strict").strip()
            if line == "format binary_little_endian 1.0":
                continue
            if line.startswith("format "):
                raise ValueError(
                    "the comparison benchmark requires binary_little_endian PLY"
                )
            if line.startswith("element "):
                fields = line.split()
                in_vertices = fields[1] == "vertex"
                if in_vertices:
                    vertex_count = int(fields[2])
                continue
            if line.startswith("property ") and in_vertices:
                fields = line.split()
                if fields[1] == "list":
                    raise ValueError("list-valued vertex properties are unsupported")
                scalar = _PLY_SCALAR_DTYPES.get(fields[1])
                if scalar is None:
                    raise ValueError(f"unsupported PLY scalar type: {fields[1]}")
                properties.append((fields[2], scalar))
                continue
            if line == "end_header":
                if vertex_count is None:
                    raise ValueError(f"PLY has no vertex element: {path}")
                return stream.tell(), vertex_count, np.dtype(properties)


def load_gaussian_ply(path: Path) -> GaussianPly:
    """Load and activate one 3DGS PLY without third-party PLY packages."""
    path = path.resolve()
    header_size, count, dtype = _read_ply_header(path)
    expected = {
        "x",
        "y",
        "z",
        "rot_0",
        "rot_1",
        "rot_2",
        "rot_3",
        "scale_0",
        "scale_1",
        "scale_2",
        "opacity",
        "f_dc_0",
        "f_dc_1",
        "f_dc_2",
    }
    missing = expected.difference(dtype.names or ())
    if missing:
        raise ValueError(f"3DGS PLY is missing properties: {sorted(missing)}")

    data = np.memmap(path, dtype=dtype, mode="r", offset=header_size, shape=(count,))
    means = np.column_stack((data["x"], data["y"], data["z"])).astype(
        np.float32, copy=False
    )
    quats = np.column_stack(
        (data["rot_0"], data["rot_1"], data["rot_2"], data["rot_3"])
    ).astype(np.float32, copy=False)
    quat_norm = np.linalg.norm(quats, axis=1, keepdims=True)
    quats = quats / np.maximum(quat_norm, np.float32(1.0e-12))
    scales = np.exp(
        np.column_stack((data["scale_0"], data["scale_1"], data["scale_2"])).astype(
            np.float32, copy=False
        )
    )
    raw_opacity = np.asarray(data["opacity"], dtype=np.float32)
    opacities = 1.0 / (1.0 + np.exp(-raw_opacity))
    dc = np.column_stack((data["f_dc_0"], data["f_dc_1"], data["f_dc_2"])).astype(
        np.float32, copy=False
    )

    rest_names = sorted(
        (name for name in dtype.names or () if name.startswith("f_rest_")),
        key=lambda name: int(name.rsplit("_", 1)[1]),
    )
    if not rest_names:
        coefficients = dc[:, None, :]
        degree = 0
    else:
        rest = np.column_stack([data[name] for name in rest_names]).astype(
            np.float32, copy=False
        )
        if rest.shape[1] % 3:
            raise ValueError("f_rest property count is not divisible by 3")
        coefficient_count = rest.shape[1] // 3 + 1
        degree = int(round(math.sqrt(coefficient_count) - 1))
        if (degree + 1) ** 2 != coefficient_count:
            raise ValueError("f_rest property count is not a complete SH tier")
        # Canonical Gaussian PLY stores one contiguous coefficient plane per
        # color channel. gsplat/UsdVol use [N, K, RGB].
        rest = rest.reshape(count, 3, coefficient_count - 1).transpose(0, 2, 1)
        coefficients = np.concatenate((dc[:, None, :], rest), axis=1)

    return GaussianPly(
        means=np.ascontiguousarray(means),
        quats_wxyz=np.ascontiguousarray(quats),
        scales=np.ascontiguousarray(scales),
        opacities=np.ascontiguousarray(opacities),
        sh_coefficients=np.ascontiguousarray(coefficients),
        sh_degree=degree,
        vertex_count=count,
    )


def world_to_raw_point(value: Sequence[float]) -> np.ndarray:
    """Undo DexSim's benchmark asset rotation X=-90 degrees."""
    x, y, z = (float(component) for component in value)
    return np.asarray((x, -z, y), dtype=np.float32)


def benchmark_camera_pose(
    camera_index: int,
    camera_count: int,
    frame_index: int = 0,
    motion: str = "static",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a deterministic world-space camera pose.

    Static mode uses the exact same view for every logical sensor, preventing
    content variance from being confused with batch scaling. Orbit mode moves
    every camera each frame and is reported separately as a robotics workload.
    """
    eye = np.asarray(DEFAULT_EYE_WORLD, dtype=np.float64)
    target = np.asarray(DEFAULT_TARGET_WORLD, dtype=np.float64)
    up = np.asarray(DEFAULT_UP_WORLD, dtype=np.float64)
    if motion == "static":
        return eye, target, up
    if motion != "orbit":
        raise ValueError(f"unknown camera motion profile: {motion}")

    relative = eye - target
    base_angle = 2.0 * math.pi * camera_index / max(1, camera_count)
    animation = 0.003 * frame_index
    angle = base_angle + animation
    radius_scale = 1.0 + 0.03 * math.sin(base_angle * 3.0 + animation)
    rotated = np.asarray(
        (
            relative[0] * math.cos(angle) - relative[1] * math.sin(angle),
            relative[0] * math.sin(angle) + relative[1] * math.cos(angle),
            relative[2] + 0.08 * math.sin(base_angle + animation),
        )
    )
    return target + rotated * radius_scale, target, up


def look_at_view_matrix(
    eye: Sequence[float], target: Sequence[float], up: Sequence[float]
) -> np.ndarray:
    """Build gsplat/OpenCV world-to-camera (X right, Y down, Z forward)."""
    eye_v = np.asarray(eye, dtype=np.float32)
    target_v = np.asarray(target, dtype=np.float32)
    up_v = np.asarray(up, dtype=np.float32)
    forward = target_v - eye_v
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up_v)
    right /= np.linalg.norm(right)
    camera_down = np.cross(forward, right)
    rotation = np.stack((right, camera_down, forward), axis=0)
    view = np.eye(4, dtype=np.float32)
    view[:3, :3] = rotation
    view[:3, 3] = -rotation @ eye_v
    return view


def camera_matrices(
    camera_count: int,
    width: int,
    height: int,
    frame_index: int = 0,
    motion: str = "static",
    raw_asset_coordinates: bool = False,
    fx: float = DEFAULT_FX,
    fy: float = DEFAULT_FY,
    camera_file: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if camera_file is not None:
        viewports = load_camera_viewports(camera_file, camera_count)
        return viewport_camera_matrices(viewports, width, height, frame_index, motion)
    views = []
    for index in range(camera_count):
        eye, target, up = benchmark_camera_pose(
            index, camera_count, frame_index, motion
        )
        if raw_asset_coordinates:
            eye = world_to_raw_point(eye)
            target = world_to_raw_point(target)
            up = world_to_raw_point(up)
        views.append(look_at_view_matrix(eye, target, up))
    intrinsic = np.asarray(
        ((fx, 0.0, width * 0.5), (0.0, fy, height * 0.5), (0.0, 0.0, 1.0)),
        dtype=np.float32,
    )
    intrinsics = np.repeat(intrinsic[None, ...], camera_count, axis=0)
    return np.stack(views), intrinsics


def percentile(values: Iterable[float], quantile: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def summarize_frame_times(
    frame_ms: Sequence[float],
    *,
    camera_count: int,
    width: int,
    height: int,
    gaussian_count: int,
    single_camera_mean_ms: float | None = None,
) -> Dict[str, float]:
    if not frame_ms or not all(
        math.isfinite(value) and value > 0 for value in frame_ms
    ):
        raise ValueError("positive finite measured frame times are required")
    mean_ms = statistics.fmean(frame_ms)
    views_per_second = camera_count * 1000.0 / mean_ms
    megapixels_per_second = views_per_second * width * height / 1.0e6
    gaussian_view_pairs_per_second = views_per_second * gaussian_count
    result = {
        "mean_ms": mean_ms,
        "median_ms": percentile(frame_ms, 0.50),
        "p95_ms": percentile(frame_ms, 0.95),
        "p99_ms": percentile(frame_ms, 0.99),
        "min_ms": min(frame_ms),
        "max_ms": max(frame_ms),
        "stddev_ms": statistics.pstdev(frame_ms),
        "coefficient_of_variation": (
            statistics.pstdev(frame_ms) / mean_ms if mean_ms else 0.0
        ),
        "batch_fps": 1000.0 / mean_ms,
        "one_percent_low_fps": 1000.0
        / statistics.fmean(
            sorted(frame_ms, reverse=True)[: max(1, math.ceil(len(frame_ms) * 0.01))]
        ),
        "views_per_second": views_per_second,
        "amortized_ms_per_view": mean_ms / camera_count,
        "megapixels_per_second": megapixels_per_second,
        "gaussian_view_pairs_per_second": gaussian_view_pairs_per_second,
    }
    if single_camera_mean_ms and single_camera_mean_ms > 0.0:
        serial_ms = camera_count * single_camera_mean_ms
        speedup = serial_ms / mean_ms
        result["speedup_vs_serial"] = speedup
        result["parallel_efficiency"] = speedup / camera_count
    return result


def asset_fingerprint(path: Path) -> Dict[str, Any]:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    stat = path.stat()
    return {
        "path": str(path.absolute()),
        "size_bytes": stat.st_size,
        "sha256": digest.hexdigest(),
    }


def cuda_device_identity(gpu_id: int) -> dict[str, Any]:
    """Resolve the process-local CUDA ordinal to its physical NVML UUID."""
    import ctypes

    driver = ctypes.CDLL("libcuda.so.1")
    device = ctypes.c_int()
    uuid = (ctypes.c_ubyte * 16)()
    if driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(device), gpu_id):
        raise RuntimeError(f"cannot resolve CUDA device {gpu_id}")
    get_uuid = getattr(driver, "cuDeviceGetUuid_v2", driver.cuDeviceGetUuid)
    if get_uuid(ctypes.byref(uuid), device):
        raise RuntimeError("cannot read CUDA device UUID")
    major, minor = ctypes.c_int(), ctypes.c_int()
    if driver.cuDeviceComputeCapability(
        ctypes.byref(major), ctypes.byref(minor), device
    ):
        raise RuntimeError("cannot read CUDA compute capability")
    import uuid as uuid_module

    physical_uuid = "GPU-" + str(uuid_module.UUID(bytes=bytes(uuid)))
    import pynvml

    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByUUID(physical_uuid.encode())
        memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
        name = pynvml.nvmlDeviceGetName(handle)
        version = pynvml.nvmlSystemGetDriverVersion()
        return {
            "cuda_ordinal": gpu_id,
            "uuid": physical_uuid,
            "compute_capability": f"{major.value}.{minor.value}",
            "name": name.decode() if isinstance(name, bytes) else name,
            "driver": version.decode() if isinstance(version, bytes) else version,
            "total_mib": memory.total / 2**20,
            "free_mib": memory.free / 2**20,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }
    finally:
        pynvml.nvmlShutdown()


def nvml_process_memory_mib(handle: Any, pid: int) -> float | None:
    """Sample a PID's compute/graphics residency, deduplicating NVML records."""
    import pynvml

    values = []
    for getter in (
        pynvml.nvmlDeviceGetComputeRunningProcesses,
        pynvml.nvmlDeviceGetGraphicsRunningProcesses,
    ):
        try:
            values.extend(
                int(p.usedGpuMemory) / 2**20
                for p in getter(handle)
                if p.pid == pid
                and p.usedGpuMemory is not None
                and p.usedGpuMemory < 2**60
            )
        except pynvml.NVMLError_NotSupported:
            continue
    return max(values) if values else None


def process_gpu_memory_mib(gpu_id: int) -> float | None:
    """Read this process's residency on the resolved physical CUDA device."""
    import pynvml

    identity = cuda_device_identity(gpu_id)
    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByUUID(identity["uuid"].encode())
        return nvml_process_memory_mib(handle, os.getpid())
    finally:
        pynvml.nvmlShutdown()


def save_rgb_capture(path: Path | None, rgb: np.ndarray) -> str | None:
    """Validate every RGB layer and save an immutable CPU comparison artifact."""
    if rgb.ndim != 4 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"expected uint8[C,H,W,3], got {rgb.shape}/{rgb.dtype}")
    for index, frame in enumerate(rgb):
        if float(frame.astype(np.float32).std(axis=(0, 1)).mean()) < 1.0:
            raise RuntimeError(f"camera layer {index} is blank or has no scene signal")
    if path is None:
        return None
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.ascontiguousarray(rgb), allow_pickle=False)
    return str(path)


def compare_rgb_batches(reference: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    """Compute PSNR/SSIM for every camera; no alignment or color fitting."""
    if (
        reference.shape != candidate.shape
        or reference.ndim != 4
        or reference.shape[-1] != 3
    ):
        raise ValueError(
            f"RGB batch shapes differ: {reference.shape}/{candidate.shape}"
        )
    from scipy.ndimage import gaussian_filter

    rows = []
    for index, (ref, cur) in enumerate(zip(reference, candidate)):
        x, y = ref.astype(np.float64) / 255, cur.astype(np.float64) / 255
        mse = float(np.mean((x - y) ** 2))
        mx, my = gaussian_filter(x, (1.5, 1.5, 0)), gaussian_filter(y, (1.5, 1.5, 0))
        vx = gaussian_filter(x * x, (1.5, 1.5, 0)) - mx * mx
        vy = gaussian_filter(y * y, (1.5, 1.5, 0)) - my * my
        cov = gaussian_filter(x * y, (1.5, 1.5, 0)) - mx * my
        smap = ((2 * mx * my + 0.01**2) * (2 * cov + 0.03**2)) / (
            (mx * mx + my * my + 0.01**2) * (vx + vy + 0.03**2)
        )
        ssim = (
            float(smap[5:-5, 5:-5].mean())
            if min(x.shape[:2]) > 10
            else float(smap.mean())
        )
        rows.append(
            {
                "camera_index": index,
                "mse": mse,
                "psnr_db": None if mse == 0 else -10 * math.log10(mse),
                "exact_match": mse == 0,
                "ssim": ssim,
                "mae_rgba8": float(np.abs(x - y).mean() * 255),
            }
        )
    mse = float(np.mean([r["mse"] for r in rows]))
    return {
        "reference_engine": "gsplat",
        "comparison": "captured_rgb8_no_color_fit",
        "camera_count": len(rows),
        "mse": mse,
        "exact_match": mse == 0,
        "psnr_db": None if mse == 0 else -10 * math.log10(mse),
        "ssim": float(np.mean([r["ssim"] for r in rows])),
        "worst_camera_psnr_db": min(
            (r["psnr_db"] for r in rows if r["psnr_db"] is not None), default=None
        ),
        "per_camera": rows,
    }


def write_result(path: Path | None, payload: Mapping[str, Any]) -> None:
    encoded = json.dumps(payload, indent=2, sort_keys=True)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(encoded + "\n", encoding="utf-8")
    print("RESULT_JSON=" + json.dumps(payload, sort_keys=True), flush=True)
