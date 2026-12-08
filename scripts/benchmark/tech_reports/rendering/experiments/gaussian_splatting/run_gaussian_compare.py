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

"""Run isolated cross-renderer 3DGS benchmark processes and write reports."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import socket
import statistics
import shlex
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List

from ._gaussian_compare_common import (
    SCHEMA_VERSION,
    asset_fingerprint,
    compare_rgb_batches,
    camera_matrices,
    resolve_benchmark_asset,
    cuda_device_identity,
    nvml_process_memory_mib,
)
from .gaussian_compare_html import generate_html_document
from ._paths import ASSETS_DIR, EXPERIMENT_DIR, PLATFORMS_DIR, PLATFORMS_PACKAGE
from .public_worker import (
    temporary_worker_output,
    worker_failure_summary,
    write_public_worker_log,
)
from ._gaussian_comparison_modes import (
    SPLATTING_ENGINES,
    RELIGHTING_ENGINES,
    canonical_engine,
    load_relighting_rig,
    mesh_proxy_companion,
    relighting_gaussian_pose,
    relighting_lights,
    case_approach,
    case_indirect,
    relighting_case_profile,
    relighting_profile_matches,
    public_result,
    public_payload,
)

ENGINE_NAMES = {
    "dexsim-splatting": "DexSim splatting",
    "dexsim-hybrid-raytracing": "Hybrid-Raytracing · indirect off",
    "dexsim-hybrid-raytracing-indirect": "Hybrid-Raytracing · indirect on",
    "dexsim-raytrace": "Raytrace · indirect off",
    "dexsim-raytrace-quality": "Raytrace · indirect on (quality preset)",
    "dexsim-hlod": "DexSim HLOD",
    "dexsim-bit-compressed": "DexSim Bit-compressed",
    "gsplat": "gsplat",
    "genesis-nyx": "Genesis Nyx",
    "isaacsim": "Isaac Sim RTX",
    "ovrtx": "OVRTX",
}
# Genesis Nyx and OVRTX remain explicit competitor legs because their native
# runtimes are optional and can terminate outside Python on incompatible CUDA
# or driver combinations.
DEFAULT_ENGINES = SPLATTING_ENGINES
DEFAULT_CAMERAS = (1, 4, 16, 32)


def _csv_strings(raw: str) -> List[str]:
    values = [item.strip().lower() for item in raw.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("the list must not be empty")
    return values


def _engines(raw: str) -> List[str]:
    values = [canonical_engine(value) for value in _csv_strings(raw)]
    invalid = [value for value in values if value not in ENGINE_NAMES]
    if invalid:
        raise argparse.ArgumentTypeError(
            f"unknown engines {invalid}; choose from {sorted(ENGINE_NAMES)}"
        )
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("engines must not contain duplicates")
    return values


def _cameras(raw: str) -> List[int]:
    try:
        values = [int(item) for item in _csv_strings(raw)]
    except ValueError as error:
        raise argparse.ArgumentTypeError("camera counts must be integers") from error
    if any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("camera counts must be positive")
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("camera counts must not contain duplicates")
    return values


def _skip_engine_camera(raw: str) -> tuple[str, int]:
    """Parse one ``engine:count`` cell exclusion, e.g. ``isaacsim:32``."""
    engine, separator, count = raw.partition(":")
    engine = canonical_engine(engine.strip().lower())
    if not separator or not engine or not count.strip():
        raise argparse.ArgumentTypeError(
            f"expected ENGINE:COUNT, for example isaacsim:32 (got {raw!r})"
        )
    if engine not in ENGINE_NAMES:
        raise argparse.ArgumentTypeError(
            f"unknown engine {engine!r}; choose from {sorted(ENGINE_NAMES)}"
        )
    try:
        camera_count = int(count)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"camera count must be an integer (got {count!r})"
        ) from error
    if camera_count <= 0:
        raise argparse.ArgumentTypeError("camera count must be positive")
    return engine, camera_count


def _vram_guard_reason(free_mib: int | None, minimum_mib: int) -> str | None:
    """Return a skip reason when free VRAM is below the configured guard."""
    if minimum_mib <= 0 or free_mib is None or free_mib >= minimum_mib:
        return None
    return (
        f"insufficient free VRAM: {free_mib} MiB free < {minimum_mib} MiB "
        "required; cell was not launched"
    )


def _atomic_write_text(path: Path, text: str) -> None:
    """Write a report file atomically so a crash cannot truncate earlier data."""
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _validate_variant_inputs(args: argparse.Namespace) -> None:
    """Resolve mode-specific assets and reject missing inputs before GPU startup."""
    comparison = getattr(args, "comparison", "splatting")
    if getattr(args, "capture_only", False) and (
        comparison != "relighting" or args.cameras != [1]
    ):
        raise ValueError("capture-only requires relighting with --cameras 1")
    expected_srgb = comparison == "relighting"
    if getattr(args, "dexsim_output_srgb", None) not in (None, expected_srgb):
        raise ValueError(
            "relighting requires sRGB=True; captured-SH splatting requires sRGB=False"
        )
    args.dexsim_output_srgb = expected_srgb
    # Memory admission is an IsaacSim-only host stability policy. DexSim cells
    # are always attempted, including when an older CLI lists them as guarded.
    args.vram_guard_engines = [
        engine
        for engine in getattr(args, "vram_guard_engines", ["isaacsim"])
        if engine == "isaacsim"
    ]
    args.quality_reference = canonical_engine(
        getattr(args, "quality_reference", "gsplat")
    )
    if args.engines is None:
        args.engines = list(
            RELIGHTING_ENGINES if comparison == "relighting" else SPLATTING_ENGINES
        )
    args.engines = [canonical_engine(engine) for engine in args.engines]
    allowed = set(
        RELIGHTING_ENGINES
        if comparison == "relighting"
        else (*SPLATTING_ENGINES, "gsplat", "ovrtx")
    )
    invalid = set(args.engines) - allowed
    if invalid:
        raise ValueError(
            f"{comparison} comparison does not support {sorted(invalid)}; splatting compares Genesis, relighting compares IsaacSim"
        )
    if comparison == "relighting":
        if (
            "dexsim-raytrace-quality" in args.engines
            and getattr(args, "dexsim_rt_mode", "dlss-rr") != "dlss-rr"
        ):
            raise ValueError(
                "raytrace-quality requires DLSS-RR with native-resolution DLAA"
            )
        if (
            "isaacsim" in args.engines
            and any(engine.startswith("dexsim-") for engine in args.engines)
            and getattr(args, "dexsim_rt_mode", "dlss-rr") != "dlss-rr"
        ):
            raise ValueError(
                "IsaacSim comparisons require DexSim DLSS-RR; RAW is a DexSim-only diagnostic"
            )
        if getattr(args, "dexsim_lod", None) or getattr(
            args, "dexsim_compressed", None
        ):
            raise ValueError(
                "relighting requires an uncompressed flat PLY; HLOD/compression belong in splatting"
            )
        if args.quality_reference not in ("gsplat", "none"):
            raise ValueError(
                "relighting uses visual quality comparison without a reference renderer"
            )
        args.quality_reference = "none"
        if args.camera_motion != "static":
            raise ValueError("matched relighting captures require static cameras")
        if args.relighting_rig is None:
            raise ValueError("relighting requires --relighting-rig")
        args.relighting_rig = args.relighting_rig.expanduser().resolve()
        rig = load_relighting_rig(args.relighting_rig)
        if rig.get("point_light_policy") != "two-bush-lights-only":
            raise ValueError(
                "efficiency and quality benchmarks require the shared two-bush-lights-only rig"
            )
        if rig.get("output_srgb", True) is not True:
            raise ValueError("the relighting rig must request output_srgb=True")
        if "isaacsim" in args.engines:
            if args.isaac_relighting_mdl is None:
                args.isaac_relighting_mdl = ASSETS_DIR / "GardenSHDiffuse.mdl"
            args.isaac_relighting_mdl = args.isaac_relighting_mdl.expanduser().resolve()
            if not args.isaac_relighting_mdl.is_file():
                raise ValueError(
                    f"IsaacSim relighting MDL not found: {args.isaac_relighting_mdl}"
                )
            if (
                rig.get("gaussian_ambient", 0.0)
                and args.isaac_relighting_mdl.stem != "GardenSHDiffuse"
            ):
                raise ValueError(
                    "nonzero gaussian_ambient requires GardenSHDiffuse.mdl; omit --isaac-relighting-mdl to use the bundled shader"
                )
    elif args.quality_reference == "none":
        raise ValueError(
            "splatting requires gsplat or dexsim-splatting quality reference"
        )
    if getattr(args, "asset", None) is not None:
        if args.asset_manifest is None or args.asset_root is None:
            raise ValueError(
                "--asset requires --asset-manifest and --asset-root from the launcher"
            )
        args.ply = resolve_benchmark_asset(
            args.asset, manifest_path=args.asset_manifest, assets_root=args.asset_root
        )
    args.ply = args.ply.expanduser().absolute()
    reference_engine = getattr(args, "quality_reference", "gsplat")
    # Legacy engine lists may include gsplat. It is always captured separately
    # as the quality reference, never ranked as a benchmark participant.
    args.engines = [engine for engine in args.engines if engine != "gsplat"]
    if not args.engines:
        raise ValueError(
            "select at least one benchmark participant; gsplat is reference-only"
        )
    if any(engine == reference_engine for engine, _ in args.skip_engine_camera):
        raise ValueError(
            f"{reference_engine} quality-reference captures cannot be skipped"
        )
    if reference_engine == "dexsim-splatting":
        if reference_engine not in args.engines:
            raise ValueError(
                "DexSim flat quality reference requires dexsim-splatting in --engines"
            )
        if any(not engine.startswith("dexsim-") for engine in args.engines):
            raise ValueError(
                "DexSim flat quality reference supports only requested DexSim participants"
            )
    # Preserve the previous DexSim-only --dexsim-lod invocation, while giving
    # its results an unambiguous identity in new reports.
    if (
        reference_engine == "gsplat"
        and args.dexsim_lod
        and "dexsim-hlod" not in args.engines
        and "dexsim-splatting" in args.engines
    ):
        args.engines = [
            "dexsim-hlod" if engine == "dexsim-splatting" else engine
            for engine in args.engines
        ]
        args.skip_engine_camera = [
            ("dexsim-hlod" if engine == "dexsim-splatting" else engine, count)
            for engine, count in args.skip_engine_camera
        ]
    for engine, attribute, suffix in (
        ("dexsim-hlod", "dexsim_lod", ".bhatt.dgslod"),
        ("dexsim-bit-compressed", "dexsim_compressed", ".high.gsq"),
    ):
        if engine not in args.engines:
            continue
        path = getattr(args, attribute) or args.ply.with_suffix(suffix)
        path = path.expanduser().absolute()
        if not path.is_file():
            flag = "--" + attribute.replace("_", "-")
            raise ValueError(
                f"{engine} requires {flag} pointing to an existing asset (not found: {path})"
            )
        setattr(args, attribute, path)
    if not args.ply.is_file():
        raise ValueError(f"source PLY not found: {args.ply}")
    if (
        comparison == "relighting"
        and any(
            engine.startswith("dexsim-hybrid-raytracing") for engine in args.engines
        )
        and load_relighting_rig(args.relighting_rig).get("gaussian_proxy")
        == "mesh-proxy"
    ):
        mesh_proxy_companion(args.ply)
    if args.camera_file is None:
        raise ValueError("an explicit --camera-file is required from the launcher")
    args.camera_file = args.camera_file.expanduser().resolve()
    if not args.camera_file.is_file():
        raise ValueError(f"camera JSON not found: {args.camera_file}")
    if "isaacsim" in args.engines:
        if args.isaac_experience is None:
            raise ValueError("Isaac Sim requires --isaac-experience from the launcher")
        args.isaac_experience = args.isaac_experience.expanduser().resolve()
        if not args.isaac_experience.is_file():
            raise ValueError(f"Isaac Sim experience not found: {args.isaac_experience}")


def _without_host_compiler_flags(raw: str) -> str:
    """Preserve nvcc flags while letting the selected gsplat host compiler win."""
    result = []
    skip = False
    for flag in shlex.split(raw):
        if skip:
            skip = False
            continue
        if flag in ("-ccbin", "--compiler-bindir"):
            skip = True
        elif not flag.startswith(("-ccbin=", "--compiler-bindir=")):
            result.append(flag)
    return shlex.join(result)


def _runner_command(
    args: argparse.Namespace, engine: str, camera_count: int
) -> tuple[List[str], Dict[str, str]]:
    common = [
        "--ply",
        str(args.ply),
        "--camera-count",
        str(camera_count),
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--fx",
        str(args.fx),
        "--fy",
        str(args.fy),
        "--warmup",
        str(args.warmup),
        "--measure",
        str(args.measure),
        "--gpu-id",
        str(args.gpu_id),
        "--camera-motion",
        args.camera_motion,
    ]
    if getattr(args, "camera_file", None) is not None:
        common.extend(("--camera-file", str(args.camera_file)))
    capture_path = getattr(args, "_capture_output", None)
    if capture_path:
        common.extend(("--capture-output", str(capture_path)))
    if args.capture_samples:
        sample_dir = args.output_dir / "samples"
        common.extend(
            (
                "--sample-output",
                str(
                    sample_dir
                    / f"{engine}_c{camera_count}_r{getattr(args,'_repeat',0)}.png"
                ),
            )
        )
    env = dict(os.environ)
    if engine.startswith("dexsim-"):
        if native_path := env.get("DEXSIM_PYTHONPATH"):
            env["PYTHONPATH"] = os.pathsep.join(
                filter(None, (native_path, env.get("PYTHONPATH")))
            )
        approach = case_approach(engine)
        command = [
            sys.executable,
            "-m",
            f"{PLATFORMS_PACKAGE}.dexsim_gaussian_benchmark",
            *common,
            "--renderer",
            args.dexsim_renderer,
            "--approach",
            approach,
        ]
        profile = (
            relighting_case_profile(engine, getattr(args, "max_bounces", 8))
            if approach != "splatting"
            else None
        )
        command.extend(
            (
                "--max-bounces",
                str(
                    profile["max_bounces"]
                    if profile
                    else getattr(args, "max_bounces", 8)
                ),
            )
        )
        if engine == "dexsim-raytrace-quality":
            command.extend(("--relighting-preset", "raytrace-quality"))
        if approach == "raytrace":
            command.extend(
                (
                    "--secondary-hit-limit",
                    str(profile["gaussian_settings"]["num_secondary_bounce"]),
                )
            )
        if getattr(args, "capture_only", False):
            command.append("--capture-only")
        if approach != "splatting":
            command.extend(("--relighting-rig", str(args.relighting_rig)))
            command.append(
                "--indirect-lighting"
                if case_indirect(engine)
                else "--no-indirect-lighting"
            )
            command.extend(("--rt-mode", getattr(args, "dexsim_rt_mode", "dlss-rr")))
        if getattr(args, "dexsim_output_srgb", None) is not None:
            command.append(
                "--output-srgb" if args.dexsim_output_srgb else "--no-output-srgb"
            )
        if engine == "dexsim-hlod":
            command.extend(("--lod", str(args.dexsim_lod)))
        elif engine == "dexsim-bit-compressed":
            command.extend(("--compressed", str(args.dexsim_compressed)))
        command.extend(
            (
                "--lod-target-px",
                str(args.lod_target_px),
                "--lod-max-gaussians",
                str(args.lod_max_gaussians),
            )
        )
        if args.profile_stages:
            command.append("--profile-stages")
        return command, env
    if engine == "gsplat":
        command = [
            sys.executable,
            "-m",
            f"{PLATFORMS_PACKAGE}.gsplat_gaussian_benchmark",
            *common,
            "--reference-only",
            "--packed" if args.gsplat_packed else "--no-packed",
        ]
        python_paths = [str(args.gsplat_root)] if args.gsplat_root else []
        if args.gsplat_dependency_path:
            python_paths.insert(0, str(args.gsplat_dependency_path))
        if env.get("PYTHONPATH"):
            python_paths.append(env["PYTHONPATH"])
        env.update(
            {
                "PYTHONPATH": os.pathsep.join(python_paths),
                "TORCH_EXTENSIONS_DIR": str(args.torch_extensions_dir),
                "CC": args.cc,
                "CXX": args.cxx,
                "CUDAHOSTCXX": args.cxx,
                "TORCH_CUDA_ARCH_LIST": cuda_device_identity(args.gpu_id)[
                    "compute_capability"
                ],
                "BUILD_3DGS": "1",
                "BUILD_2DGS": "0",
                "BUILD_3DGUT": "0",
            }
        )
        env["NVCC_CCBIN"] = args.cc
        for name in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS"):
            if name in env:
                env[name] = _without_host_compiler_flags(env[name])
        return command, env
    if engine == "genesis-nyx":
        return [
            str(args.genesis_python),
            "-m",
            f"{PLATFORMS_PACKAGE}.genesis_gaussian_benchmark",
            *common,
        ], env
    if engine == "isaacsim":
        command = [
            str(args.isaac_python),
            "-m",
            f"{PLATFORMS_PACKAGE}.isaacsim_gaussian_benchmark",
            *common,
            "--batch-api",
            args.isaac_batch_api,
        ]
        command.extend(("--max-bounces", str(getattr(args, "max_bounces", 8))))
        if getattr(args, "capture_only", False):
            command.append("--capture-only")
        command.extend(
            (
                "--relighting-rig",
                str(args.relighting_rig),
                "--relighting-mdl",
                str(args.isaac_relighting_mdl),
            )
        )
        isaac_experience = getattr(args, "isaac_experience", None)
        if isaac_experience is not None:
            command.extend(("--experience", str(isaac_experience)))
        return command, env
    command = [
        sys.executable,
        "-m",
        f"{PLATFORMS_PACKAGE}.ovrtx_gaussian_benchmark",
        *common,
    ]
    if args.ovrtx_source_root:
        command.extend(("--ovrtx-source-root", str(args.ovrtx_source_root)))
    return command, env


def _parse_result(output: str) -> Dict[str, Any] | None:
    for line in reversed(output.splitlines()):
        if line.startswith("RESULT_JSON="):
            result = json.loads(line[len("RESULT_JSON=") :])
            return result if isinstance(result, dict) else None
    return None


def _publication_result_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Keep external measurements and replace absent failure text safely."""
    result = public_result(row)
    if result.get("status") not in ("ok", "skipped", "unsupported") and not result.get(
        "reason"
    ):
        result["reason"] = worker_failure_summary(
            result.get("returncode"), timed_out=bool(result.get("timed_out"))
        )
    return result


def _resume_results(args: argparse.Namespace) -> List[Dict[str, Any]]:
    """Reuse compatible completed cells without launching them a second time."""
    source = getattr(args, "resume_from", None)
    if source is None:
        return []
    if args.comparison != "relighting":
        raise ValueError("--resume-from currently supports relighting matrices")
    source = source.expanduser().resolve()
    report = json.loads(source.read_text(encoding="utf-8"))
    config = report["configuration"]
    expected = {
        "comparison": "relighting",
        "resolution": [args.width, args.height],
        "camera_motion": args.camera_motion,
        "warmup": args.warmup,
        "measure": args.measure,
        "repeats": args.repeats,
        "max_bounces": args.max_bounces,
        "capture_only": args.capture_only,
    }
    for field, value in expected.items():
        if config.get(field) != value:
            raise ValueError(f"resume input differs for {field}")
    signatures = {
        "asset": asset_fingerprint(args.ply)["sha256"],
        "camera_file": asset_fingerprint(args.camera_file)["sha256"],
        "relighting_rig": asset_fingerprint(args.relighting_rig)["sha256"],
    }
    rig = load_relighting_rig(args.relighting_rig)
    rows = []
    for row in report.get("results", []):
        if (
            row.get("status") != "ok"
            or row.get("case_engine") not in args.engines
            or row.get("camera_count") not in args.cameras
            or row.get("repeat", 0) >= args.repeats
        ):
            continue
        if (
            int(row.get("camera_count", 0)) > 1
            and row.get("batch_scene_layout") != "shared-scene"
        ):
            raise ValueError(
                "resume multi-camera cells must use the shared-scene relighting layout"
            )
        if (
            any(
                (row.get(field) or {}).get("sha256") != value
                for field, value in signatures.items()
            )
            or row.get("output_srgb") is not args.dexsim_output_srgb
            or row.get("indirect_lighting_enabled")
            is not case_indirect(row["case_engine"])
            or row.get("light_shadows_enabled") is not True
            or row.get("gs_shadow_on_gs") is not True
            or not relighting_profile_matches(
                row, relighting_case_profile(row["case_engine"], args.max_bounces)
            )
            or [light.get("intensity") for light in row.get("relighting_lights", [])]
            != [
                light["intensity"]
                for light in relighting_lights(
                    rig,
                    engine=(
                        "dexsim"
                        if row["case_engine"].startswith("dexsim-")
                        else "isaacsim"
                    ),
                )
            ]
            or (
                row["case_engine"].startswith("dexsim-raytrace")
                and (
                    (row.get("gaussian_hit_limits") or {}).get("primary") != 0
                    or (row.get("gaussian_hit_limits") or {}).get("secondary")
                    != relighting_case_profile(row["case_engine"], args.max_bounces)[
                        "gaussian_settings"
                    ]["num_secondary_bounce"]
                )
            )
            or (
                row["case_engine"] == "isaacsim"
                and (row.get("relighting_mdl") or {}).get("sha256")
                != asset_fingerprint(args.isaac_relighting_mdl)["sha256"]
            )
            or (
                row["case_engine"] == "isaacsim"
                and (
                    row.get("isaac_lighting_profile") != "full-effects"
                    or row.get("mesh_light_sampling_enabled") is not True
                    or (row.get("renderer_settings") or {}).get("/rtx/rtpt/maxBounces")
                    != args.max_bounces
                    or (row.get("renderer_settings") or {}).get("/rtx/post/tonemap/op")
                    != 3
                    or (row.get("renderer_settings") or {}).get(
                        "/rtx/post/tonemap/enableSrgbToGamma"
                    )
                    is not True
                )
            )
        ):
            raise ValueError(
                "resume cell has an incompatible scene, output or lighting mode"
            )
        if not Path(row.get("capture_output") or "").is_file():
            raise ValueError("resume cell's captured RGB file is missing")
        row["resume_source"] = str(source)
        rows.append(row)
    args._resume_source = asset_fingerprint(source)
    return rows


def _isaac_batch_memory_reason(
    results: List[Dict[str, Any]],
    cameras: int,
    free_mib: int,
    reserve_mib: int,
) -> str | None:
    """Predict only IsaacSim batch capacity from its smaller successful cells."""
    observations = {}
    for row in results:
        count = int(row.get("camera_count", 0))
        peak = row.get("sampled_process_peak_mib")
        if (
            row.get("status") == "ok"
            and row.get("case_engine") == "isaacsim"
            and 0 < count < cameras
            and isinstance(peak, (int, float))
            and peak > 0
        ):
            observations[count] = max(observations.get(count, 0), float(peak))
    points = sorted(observations.items())
    if len(points) < 2:
        return None
    first, last = points[-2:]
    growth = max(0.0, (last[1] - first[1]) / (last[0] - first[0]))
    predicted = last[1] + growth * (cameras - last[0])
    required = math.ceil(predicted * 1.10) + reserve_mib
    return (
        f"not launched: measured peak growth predicts {predicted:.0f} MiB; with 10% headroom and {reserve_mib} MiB reserve, {required} MiB is required but only {free_mib} MiB is free"
        if required > free_mib
        else None
    )


def _run_matrix(args: argparse.Namespace) -> List[Dict[str, Any]]:
    """Run every measured cell serially and preserve logs and sampled peak VRAM."""
    import pynvml

    lighting_contract = (
        {
            field: asset_fingerprint(path)["sha256"]
            for field, path in (
                ("asset", args.ply),
                ("camera_file", args.camera_file),
                ("relighting_rig", args.relighting_rig),
            )
        }
        if getattr(args, "comparison", "splatting") == "relighting"
        else {}
    )
    scene_rig = (
        load_relighting_rig(args.relighting_rig)
        if getattr(args, "comparison", "splatting") == "relighting"
        else {}
    )
    expected_meshes = (
        len(scene_rig.get("mesh_props", []))
        if (scene_rig.get("mesh_animation") or {}).get("enabled", False)
        else 0
    )
    results = _resume_results(args)
    completed_cells = {
        (row["case_engine"], row["camera_count"], row.get("repeat", 0))
        for row in results
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logs = args.output_dir / "logs"
    logs.mkdir(exist_ok=True)
    identity = cuda_device_identity(args.gpu_id)
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByUUID(identity["uuid"].encode())
    try:
        skipped_cells = set(getattr(args, "skip_engine_camera", []))
        guard_engines = set(getattr(args, "vram_guard_engines", [])) & {"isaacsim"}
        min_free_vram_mib = int(getattr(args, "min_free_vram_mib", 0) or 0)
        for repeat in range(args.repeats):
            reference_engine = getattr(args, "quality_reference", "gsplat")
            participants = [value for value in args.engines if value != "gsplat"]
            engines = (
                ["gsplat", *participants]
                if reference_engine == "gsplat"
                else participants
            )
            for engine in engines:
                for camera_count in args.cameras:
                    tag = f"{engine}_c{camera_count}_r{repeat}"
                    if (engine, camera_count, repeat) in completed_cells:
                        print(f"{tag}: resumed existing successful capture", flush=True)
                        continue
                    if (engine, camera_count) in skipped_cells:
                        print(
                            f"{tag}: skipped (--skip-engine-camera "
                            f"{engine}:{camera_count})",
                            flush=True,
                        )
                        continue
                    if (
                        getattr(args, "comparison", "splatting") == "relighting"
                        and engine == "isaacsim"
                        and camera_count > 1
                        and getattr(args, "guard_batch_memory", True)
                    ):
                        free_mib = int(
                            pynvml.nvmlDeviceGetMemoryInfo(handle).free // (1024 * 1024)
                        )
                        reason = _isaac_batch_memory_reason(
                            results,
                            camera_count,
                            free_mib,
                            args.batch_memory_reserve_mib,
                        )
                        if reason is not None:
                            results.append(
                                {
                                    "schema": SCHEMA_VERSION,
                                    "status": "skipped",
                                    "reason": reason,
                                    "case_engine": engine,
                                    "camera_count": camera_count,
                                    "repeat": repeat,
                                    "skipped_by_batch_memory_guard": True,
                                    "gpu_identity": identity,
                                }
                            )
                            _write_reports(args, results)
                            print(f"{tag}: skipped ({reason})", flush=True)
                            continue
                    if engine in guard_engines and min_free_vram_mib > 0:
                        free_mib = int(
                            pynvml.nvmlDeviceGetMemoryInfo(handle).free // (1024 * 1024)
                        )
                        guard_reason = _vram_guard_reason(free_mib, min_free_vram_mib)
                        print(
                            f"{tag}: free VRAM {free_mib} MiB "
                            f"(guard {min_free_vram_mib} MiB)",
                            flush=True,
                        )
                        if guard_reason is not None:
                            blocked = {
                                "schema": SCHEMA_VERSION,
                                "status": "failed",
                                "reason": guard_reason,
                                "error_log_tail": guard_reason,
                                "returncode": None,
                                "timed_out": False,
                                "capture_output": None,
                                "case_engine": engine,
                                "result_role": (
                                    "quality-reference"
                                    if engine == "gsplat"
                                    else "participant"
                                ),
                                "is_quality_reference": engine == reference_engine,
                                "camera_count": camera_count,
                                "repeat": repeat,
                                "command": [],
                                "log_path": None,
                                "sampled_process_peak_mib": None,
                                "memory_samples": 0,
                                "memory_sample_interval_ms": 50,
                                "gpu_identity": identity,
                                "elapsed_process_s": 0.0,
                                "skipped_by_vram_guard": True,
                            }
                            results.append(blocked)
                            _write_reports(args, results)
                            print(f"{tag}: failed ({guard_reason})", flush=True)
                            continue
                    args._repeat = repeat
                    args._capture_output = (
                        args.output_dir / "captures" / f"{tag}.npy"
                    ).resolve()
                    command, env = _runner_command(args, engine, camera_count)
                    env["PYTHONUNBUFFERED"] = "1"
                    env["PYTHONDONTWRITEBYTECODE"] = "1"
                    # Parent and worker resolve the same CUDA ordinal under this mask.
                    # Preserve CUDA ordinal mapping; never remask a nonzero ordinal.
                    if os.environ.get("CUDA_VISIBLE_DEVICES") is not None:
                        env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
                    log_path = logs / f"{tag}.log"
                    peak = None
                    samples = 0
                    started = time.monotonic()
                    print(f"{tag}: starting", flush=True)
                    child = None
                    launch_error = None
                    timed_out = False
                    with temporary_worker_output(args.output_dir) as log:
                        try:
                            child = subprocess.Popen(
                                command,
                                stdout=log,
                                stderr=subprocess.STDOUT,
                                env=env,
                                text=True,
                            )
                        except OSError as error:
                            launch_error = (
                                f"Worker could not be started ({type(error).__name__})."
                            )
                            log.write(launch_error + "\n")
                        while child is not None and child.poll() is None:
                            used = nvml_process_memory_mib(handle, child.pid)
                            if used is not None:
                                peak = max(peak or 0.0, used)
                                samples += 1
                            if time.monotonic() - started > args.timeout:
                                child.terminate()
                                try:
                                    child.wait(timeout=10)
                                except subprocess.TimeoutExpired:
                                    child.kill()
                                    child.wait()
                                timed_out = True
                                break
                            time.sleep(0.05)
                        log.seek(0)
                        output = log.read()
                    try:
                        result = _parse_result(output)
                    except json.JSONDecodeError:
                        launch_error = "Worker returned invalid benchmark result JSON."
                        result = None
                    if child is None or child.returncode != 0 or result is None:
                        result = {
                            "schema": SCHEMA_VERSION,
                            "status": "failed",
                            "returncode": child.returncode if child else None,
                            "reason": worker_failure_summary(
                                child.returncode if child else None,
                                timed_out=timed_out,
                                launch_error=launch_error,
                            ),
                            "error_log_tail": worker_failure_summary(
                                child.returncode if child else None,
                                timed_out=timed_out,
                                launch_error=launch_error,
                            ),
                            "timed_out": timed_out,
                        }
                    elif result.get("status") != "ok":
                        result["reason"] = (
                            "Worker reported an unsuccessful configuration; renderer diagnostics are omitted."
                        )
                        for field in ("error", "error_log_tail", "traceback"):
                            result.pop(field, None)
                    result.update(
                        {
                            "case_engine": engine,
                            "result_role": (
                                "quality-capture"
                                if args.capture_only
                                else (
                                    "quality-reference"
                                    if engine == "gsplat"
                                    else "participant"
                                )
                            ),
                            "is_quality_reference": engine == reference_engine,
                            "camera_count": camera_count,
                            "repeat": repeat,
                            "command": command,
                            "log_path": str(log_path.resolve()),
                            "sampled_process_peak_mib": peak,
                            "memory_samples": samples,
                            "memory_sample_interval_ms": 50,
                            "gpu_identity": identity,
                            "elapsed_process_s": time.monotonic() - started,
                        }
                    )
                    if result.get("status") == "ok":
                        if getattr(
                            args, "comparison", "splatting"
                        ) == "relighting" and (
                            result.get("comparison") != "relighting"
                            or result.get("indirect_lighting_enabled")
                            is not case_indirect(engine)
                            or result.get("gs_shadow_on_gs") is not True
                            or result.get("light_shadows_enabled") is not True
                            or (result.get("relighting_rig") or {}).get("sha256")
                            != lighting_contract["relighting_rig"]
                            or (result.get("asset") or {}).get("sha256")
                            != lighting_contract["asset"]
                            or (result.get("camera_file") or {}).get("sha256")
                            != lighting_contract["camera_file"]
                            or result.get("resolution") != [args.width, args.height]
                            or result.get("scene_count") != 1
                            or result.get("gaussian_instance_count") != 1
                            or result.get("output_srgb") is not args.dexsim_output_srgb
                            or (
                                engine == "isaacsim"
                                and (
                                    result.get("isaac_lighting_profile")
                                    != "full-effects"
                                    or result.get("mesh_light_sampling_enabled")
                                    is not True
                                )
                            )
                            or (
                                expected_meshes
                                and (
                                    (result.get("mesh_animation") or {}).get(
                                        "props_per_scene"
                                    )
                                    != expected_meshes
                                    or not (result.get("mesh_animation") or {}).get(
                                        "motion_verified", False
                                    )
                                )
                            )
                        ):
                            result.update(
                                status="failed",
                                reason="worker did not return the requested case, output color, shadow, asset, camera and light-rig contract",
                            )
                        if not result.get("capture_output") or (
                            engine != "gsplat"
                            and not args.capture_only
                            and not result.get("frame_times_ms")
                        ):
                            result.update(
                                status="failed",
                                reason="worker omitted all-layer capture or raw timings",
                            )
                    write_public_worker_log(log_path, _publication_result_row(result))
                    results.append(result)
                    _write_reports(args, results)
                    print(f"{tag}: {result['status']} peak={peak} MiB", flush=True)
                    if (
                        result["status"] not in ("ok", "skipped")
                        and not args.keep_going
                    ):
                        return results
    finally:
        pynvml.nvmlShutdown()
    return results


def _add_batch_quality(
    results: List[Dict[str, Any]], reference_engine: str = "gsplat"
) -> None:
    """Compare each camera batch with the selected engine's matching repeat."""
    import numpy as np

    references = {
        (r["camera_count"], r.get("repeat", 0)): r
        for r in results
        if r.get("status") == "ok" and r.get("case_engine") == reference_engine
    }
    for result in results:
        if result.get("status") != "ok":
            continue
        if (
            reference_engine == "none"
            or result.get("case_engine") == "isaacsim"
            or result.get("comparison") == "relighting"
        ):
            result["quality"] = {
                "status": "not_applicable",
                "reason": "visual relighting comparison; no PSNR/SSIM reference",
            }
            result.pop("sample_validation", None)
            for metric in ("psnr_db", "ssim", "worst_camera_psnr_db"):
                result.get("metrics", {}).pop(metric, None)
            continue
        reference = references.get((result["camera_count"], result.get("repeat", 0)))
        if reference is None:
            result["quality"] = {"status": "missing_reference"}
            result.update(
                status="failed",
                reason=f"PSNR requires a completed {reference_engine} cell with matching camera count and repeat",
            )
            continue
        contract_error = None
        for field in ("asset", "camera_file"):
            current_value = result.get(field)
            reference_value = reference.get(field)
            current_sha = (
                current_value.get("sha256")
                if isinstance(current_value, dict)
                else (
                    asset_fingerprint(Path(current_value))["sha256"]
                    if current_value
                    else None
                )
            )
            reference_sha = (
                reference_value.get("sha256")
                if isinstance(reference_value, dict)
                else (
                    asset_fingerprint(Path(reference_value))["sha256"]
                    if reference_value
                    else None
                )
            )
            if current_sha != reference_sha:
                contract_error = f"quality contract differs for {field}: {current_sha}/{reference_sha}"
        if result.get("resolution") != reference.get("resolution") or result.get(
            "sh_degree"
        ) != reference.get("sh_degree"):
            contract_error = (
                "quality comparison requires matching resolution and SH degree"
            )
        if (
            result.get("camera_motion") != reference.get("camera_motion")
            or result.get("warmup_frames") != reference.get("warmup_frames")
            or result.get("measure_frames") != reference.get("measure_frames")
        ):
            contract_error = (
                "quality comparison requires matching motion and final frame index"
            )
        if contract_error:
            result["quality"] = {
                "status": "contract_mismatch",
                "reason": contract_error,
            }
            result.update(status="failed", reason=contract_error)
            continue
        ref = np.load(reference["capture_output"], allow_pickle=False)
        cur = np.load(result["capture_output"], allow_pickle=False)
        quality = compare_rgb_batches(ref, cur)
        quality.update(
            reference_engine=reference_engine,
            reference_self_match=result is reference,
            status="measured",
            reference_capture=reference["capture_output"],
            reference_capture_sha256=asset_fingerprint(
                Path(reference["capture_output"])
            )["sha256"],
            capture_sha256=asset_fingerprint(Path(result["capture_output"]))["sha256"],
        )
        result["quality"] = quality
        result["metrics"].update(psnr_db=quality["psnr_db"], ssim=quality["ssim"])


def _add_scaling_metrics(results: Iterable[Dict[str, Any]]) -> None:
    valid = [
        result
        for result in results
        if result.get("status") == "ok" and result.get("case_engine") != "gsplat"
    ]
    single_by_engine = {
        (result["case_engine"], result.get("repeat", 0)): float(
            result["metrics"]["mean_ms"]
        )
        for result in valid
        if int(result["camera_count"]) == 1
    }
    for result in valid:
        single_ms = single_by_engine.get(
            (result["case_engine"], result.get("repeat", 0))
        )
        if single_ms is None:
            continue
        camera_count = int(result["camera_count"])
        mean_ms = float(result["metrics"]["mean_ms"])
        speedup = camera_count * single_ms / mean_ms
        # The prefix contains different views. N*T(view0) is an estimate,
        # not a measured serial execution of those same N views.
        result["metrics"]["estimated_speedup_vs_repeated_first_view"] = speedup
        result["metrics"]["estimated_parallel_efficiency"] = speedup / camera_count
        result["metrics"]["throughput_scaling_vs_1_camera"] = float(
            result["metrics"]["views_per_second"]
        ) / float(
            next(
                item["metrics"]["views_per_second"]
                for item in valid
                if item["case_engine"] == result["case_engine"]
                and item.get("repeat", 0) == result.get("repeat", 0)
                and int(item["camera_count"]) == 1
            )
        )


def _add_sample_validation(results: Iterable[Dict[str, Any]]) -> None:
    """Compare aligned one-camera captures after all timed work is complete."""
    from PIL import Image
    import numpy as np

    valid = [
        result
        for result in results
        if result.get("status") == "ok"
        and result.get("case_engine") != "isaacsim"
        and result.get("comparison") != "relighting"
        and int(result.get("camera_count", 0)) == 1
        and result.get("sample_output")
    ]
    by_engine = {result["case_engine"]: result for result in valid}
    reference_engine = "gsplat" if "gsplat" in by_engine else "dexsim-splatting"
    reference_result = by_engine.get(reference_engine)
    if reference_result is None:
        return
    reference_path = Path(reference_result["sample_output"])
    if not reference_path.is_file():
        return
    reference = np.asarray(Image.open(reference_path).convert("RGB"), dtype=np.float32)
    for result in valid:
        sample_path = Path(result["sample_output"])
        if not sample_path.is_file():
            continue
        payload = sample_path.read_bytes()
        sample = np.asarray(Image.open(sample_path).convert("RGB"), dtype=np.float32)
        validation: Dict[str, Any] = {
            "sha256": hashlib.sha256(payload).hexdigest(),
            "shape": list(sample.shape),
            "mean_rgba8": float(sample.mean()),
            "nonzero_fraction": float(np.count_nonzero(sample) / sample.size),
        }
        if sample.shape == reference.shape:
            error = sample - reference
            mse = float(np.mean(error * error))
            validation.update(
                {
                    "reference_engine": reference_engine,
                    "mae_rgba8": float(np.mean(np.abs(error))),
                    "rmse_rgba8": math.sqrt(mse),
                    "psnr_db": (
                        float("inf")
                        if mse == 0.0
                        else 20.0 * math.log10(255.0 / math.sqrt(mse))
                    ),
                }
            )
        result["sample_validation"] = validation


def _cell(result: Dict[str, Any] | None) -> str:
    if result is None:
        return "not run"
    if result.get("status") == "unsupported":
        return "unsupported"
    if result.get("status") != "ok":
        return "FAILED"
    metrics = result["metrics"]
    return (
        f"{metrics['mean_ms']:.3f} / {metrics['p95_ms']:.3f} ms; "
        f"{metrics['views_per_second']:.1f} views/s"
    )


def markdown_report(args: argparse.Namespace, results: List[Dict[str, Any]]) -> str:
    """Describe efficiency and the quality contract for the selected comparison."""
    if getattr(args, "capture_only", False):
        budget_note = f"{args.max_bounces} bounces"
        if "dexsim-raytrace-quality" in args.engines:
            budget_note = f"standard cases: {args.max_bounces} bounces; Raytrace-quality: 16 bounces"
        return (
            f"# Relighting quality captures\n\n{args.width}×{args.height}; "
            f"{budget_note}, 1 SPP. Render frames are not timed; "
            "efficiency comes from the low-resolution batch matrix.\n"
        )
    relighting = getattr(args, "comparison", "splatting") == "relighting"
    reference = getattr(args, "quality_reference", "gsplat")
    summarized = aggregate_repeats(
        [row for row in results if row.get("case_engine") != "gsplat"]
    )
    lines = [
        "# 3DGS " + ("relighting" if relighting else "splatting") + " benchmark",
        "",
        f"Asset: `{args.ply}`; {args.width}x{args.height}; {args.warmup} warmup / {args.measure} measured frames per process.",
        "",
        "Every cell completes a synchronized batch. RGB readback is outside timing.",
        (
            "Hybrid-Raytracing and Raytrace with/without Gaussian indirect lighting, the extra Raytrace-quality preset, plus IsaacSim full native GI and mesh-light sampling. Mesh, light and Gaussian shadow controls stay on. Output_srgb=True. Quality uses matched captures without PSNR/SSIM."
            if relighting
            else f"DexSim splatting versus Genesis. PSNR/SSIM reference: {reference}. IsaacSim is evaluated separately in relighting."
        ),
        "",
        "Renderer | Cameras | Completed processes | Batch FPS | Views/s | Mean ms | P95 ms | Peak VRAM MiB"
        + ("" if relighting else " | PSNR dB | SSIM"),
        "--- | ---: | ---: | ---: | ---: | ---: | ---: | ---:"
        + ("" if relighting else " | ---: | ---:"),
    ]

    def fmt(value: Any, digits: int = 3) -> str:
        return "—" if value is None else f"{value:.{digits}f}"

    for row in summarized:
        metrics = row.get("metrics", {}) if row.get("status") == "ok" else {}
        values = [
            ENGINE_NAMES.get(row["case_engine"], row["case_engine"]),
            str(row["camera_count"]),
            (
                str(row.get("completed_repeats", 1))
                if row.get("status") == "ok"
                else str(row.get("status"))
            ),
            fmt(metrics.get("batch_fps")),
            fmt(metrics.get("views_per_second")),
            fmt(metrics.get("mean_ms")),
            fmt(metrics.get("p95_ms")),
            fmt(row.get("sampled_process_peak_mib"), 1),
        ]
        if not relighting:
            quality = row.get("quality", {})
            values.extend(
                [
                    (
                        "inf (exact)"
                        if quality.get("exact_match")
                        else fmt(quality.get("psnr_db"))
                    ),
                    fmt(quality.get("ssim"), 5),
                ]
            )
        lines.append(" | ".join(values))
    lines.extend(
        [
            "",
            "Batch FPS = 1000 / mean batch ms; views/s = cameras × batch FPS.",
            "Each cell runs once by default; additional fresh-process repeats are explicit. Raw frame times and process peaks are retained in JSON.",
            "NVML samples process peak VRAM every 50 ms across startup and rendering; short spikes may be missed.",
        ]
    )
    for row in summarized:
        if row.get("status") != "ok":
            lines.append(
                f"- {row['case_engine']} c{row['camera_count']}: {row.get('reason') or row.get('error_log_tail', 'failed')}"
            )
    return "\n".join(lines) + "\n"


def aggregate_repeats(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Report medians across complete fresh processes; retain failures visibly."""
    import copy

    grouped = {}
    for r in results:
        grouped.setdefault((r.get("case_engine"), r.get("camera_count")), []).append(r)
    rows = []
    for key, group in grouped.items():
        good = [r for r in group if r.get("status") == "ok"]
        row = copy.deepcopy(good[-1] if good else group[-1])
        row["repeat_count"] = len(group)
        row["completed_repeats"] = len(good)
        if len(good) != len(group):
            if all(item.get("status") in ("skipped", "unsupported") for item in group):
                rows.append(row)
                continue
            row["status"] = "failed"
            failure = next(item for item in group if item.get("status") != "ok")
            row["reason"] = (
                failure.get("reason")
                or failure.get("error")
                or failure.get("error_log_tail")
                or "incomplete repeat matrix"
            )
            row["error_log_tail"] = failure.get("error_log_tail") or row["reason"]
        elif good:
            for field in (
                "world_create_ms",
                "source_load_ms",
                "clone_setup_ms",
                "asset_load_ms",
                "first_frame_ms",
                "process_memory_before_mib",
                "process_memory_after_load_mib",
                "process_memory_after_warmup_mib",
                "process_memory_after_measure_mib",
            ):
                values = [r.get(field) for r in good]
                if all(isinstance(value, (float, int)) for value in values):
                    row[field] = statistics.median(values)
            row["metrics"] = {
                k: statistics.median([float(r["metrics"][k]) for r in good])
                for k in good[0]["metrics"]
                if all(isinstance(r["metrics"].get(k), (float, int)) for r in good)
            }
            means = [r["metrics"]["mean_ms"] for r in good]
            row["between_process_mean_ms"] = means
            med = statistics.median(means)
            row["between_process_mad_ms"] = statistics.median(
                [abs(v - med) for v in means]
            )
            row["sampled_process_peak_mib"] = max(
                (r.get("sampled_process_peak_mib") or 0) for r in good
            )
            if all(r.get("quality", {}).get("status") == "measured" for r in good):
                q = copy.deepcopy(good[0]["quality"])
                for k in ("psnr_db", "ssim", "worst_camera_psnr_db"):
                    v = [r["quality"].get(k) for r in good]
                    q[k] = (
                        statistics.median(v) if all(x is not None for x in v) else None
                    )
                row["quality"] = q
        rows.append(row)
    return rows


def _source_file_hashes() -> dict[str, str]:
    return {
        path.name: asset_fingerprint(path)["sha256"]
        for directory in (EXPERIMENT_DIR, PLATFORMS_DIR, ASSETS_DIR)
        for path in sorted(directory.glob("*.py"))
    }


def _write_reports(
    args: argparse.Namespace, results: List[Dict[str, Any]]
) -> List[Path]:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = [_publication_result_row(row) for row in results]
    participants = [
        result for result in results if result.get("case_engine") != "gsplat"
    ]
    references = [result for result in results if result.get("case_engine") == "gsplat"]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = args.output_stem or f"gaussian_compare_{stamp}"
    json_path = args.output_dir / f"{stem}.json"
    csv_path = args.output_dir / f"{stem}.csv"
    markdown_path = args.output_dir / f"{stem}.md"
    html_path = args.output_dir / f"{stem}.html"
    _, intrinsics = camera_matrices(
        max(args.cameras),
        args.width,
        args.height,
        fx=args.fx,
        fy=args.fy,
        camera_file=getattr(args, "camera_file", None),
    )
    reference_engine = getattr(args, "quality_reference", "gsplat")
    reference_name = (
        "gsplat classic"
        if reference_engine == "gsplat"
        else (
            "DexSim flat splatting"
            if reference_engine == "dexsim-splatting"
            else "none (visual relighting comparison)"
        )
    )
    lighting_rig = (
        load_relighting_rig(args.relighting_rig)
        if reference_engine == "none" and getattr(args, "relighting_rig", None)
        else None
    )
    payload = {
        "schema": SCHEMA_VERSION,
        "created_at": datetime.now().astimezone().isoformat(),
        "summary": (
            []
            if getattr(args, "capture_only", False)
            else aggregate_repeats(participants)
        ),
        "provenance": {
            "resume_source": getattr(args, "_resume_source", None),
            "host": socket.gethostname(),
            "source_files": getattr(args, "_source_files", None)
            or _source_file_hashes(),
        },
        "configuration": {
            "capture_only": getattr(args, "capture_only", False),
            "max_bounces": getattr(args, "max_bounces", 8),
            "samples_per_pixel": 1,
            "tone_mapping": {
                "enabled": lighting_rig is not None,
                "operator": "per-engine",
                "engines": {"dexsim": "aces", "isaacsim": "modified-reinhard"},
                "exposure": 1.0,
            },
            "case_profiles": (
                {
                    engine: relighting_case_profile(engine, args.max_bounces)
                    for engine in args.engines
                }
                if lighting_rig is not None
                else {}
            ),
            "comparison": getattr(args, "comparison", "splatting"),
            "run_kind": (
                "smoke" if args.warmup < 32 or args.measure < 50 else "benchmark"
            ),
            "dexsim_rt_mode": (
                getattr(args, "dexsim_rt_mode", "dlss-rr")
                if reference_engine == "none"
                else "raw"
            ),
            "dexsim_output_srgb": getattr(
                args,
                "dexsim_output_srgb",
                getattr(args, "comparison", "splatting") == "relighting",
            ),
            "output_srgb": getattr(
                args,
                "dexsim_output_srgb",
                getattr(args, "comparison", "splatting") == "relighting",
            ),
            "light_shadow_policy": "mesh-and-light-enabled",
            "point_light_policy": (
                lighting_rig.get("point_light_policy")
                if lighting_rig is not None
                else None
            ),
            "gaussian_shadow_policy": "requested-enabled for meshes and Gaussian fields",
            "batch_scene_layout": (
                "shared-scene" if reference_engine == "none" else "replicated-arenas"
            ),
            "mesh_animation": (
                lighting_rig.get("mesh_animation") if lighting_rig is not None else None
            ),
            "mesh_props": (
                lighting_rig.get("mesh_props") if lighting_rig is not None else None
            ),
            "relighting_rig": (
                asset_fingerprint(args.relighting_rig)
                if getattr(args, "relighting_rig", None) and reference_engine == "none"
                else None
            ),
            "relighting_lights": (
                relighting_lights(lighting_rig) if lighting_rig is not None else None
            ),
            "relighting_lights_by_engine": (
                {
                    engine: relighting_lights(lighting_rig, engine=engine)
                    for engine in ("dexsim", "isaacsim")
                }
                if lighting_rig is not None
                else None
            ),
            "lighting_unit_policy": "Engine scene-intensity inputs; not radiometrically calibrated",
            "gaussian_ambient": (
                lighting_rig.get("gaussian_ambient", 0.0)
                if lighting_rig is not None
                else None
            ),
            "isaac_relighting_mdl": (
                asset_fingerprint(args.isaac_relighting_mdl)
                if lighting_rig is not None and "isaacsim" in args.engines
                else None
            ),
            "isaac_lighting_profile": (
                "full-effects"
                if lighting_rig is not None and "isaacsim" in args.engines
                else None
            ),
            "scene": lighting_rig.get("scene") if lighting_rig is not None else None,
            "light_placement": (
                lighting_rig.get("light_placement")
                if lighting_rig is not None
                else None
            ),
            "blender_source": (
                lighting_rig.get("blender_source") if lighting_rig is not None else None
            ),
            "gaussian_pose": (
                relighting_gaussian_pose(lighting_rig)
                if lighting_rig is not None
                else None
            ),
            "gaussian_proxy": (
                lighting_rig.get("gaussian_proxy") if lighting_rig is not None else None
            ),
            "camera_workload": (
                lighting_rig.get("camera_workload")
                if lighting_rig is not None
                else None
            ),
            "indirect_modes": (
                {engine: case_indirect(engine) for engine in args.engines}
                if reference_engine == "none"
                else None
            ),
            "ply": str(args.ply),
            "asset_selection": (
                str(args.asset) if getattr(args, "asset", None) is not None else None
            ),
            "engines": [engine for engine in args.engines if engine != "gsplat"],
            "reference_engine": reference_engine,
            "reference_result_source": (
                "reference_results"
                if reference_engine == "gsplat"
                else "results" if reference_engine == "dexsim-splatting" else "none"
            ),
            "cameras": args.cameras,
            "skipped_cells": list(getattr(args, "_skipped_cells", [])),
            "resolution": [args.width, args.height],
            "fx_fy": [float(intrinsics[0, 0, 0]), float(intrinsics[0, 1, 1])],
            "intrinsics_per_view": intrinsics.tolist(),
            "synthetic_fx_fy": [args.fx, args.fy],
            "camera_motion": args.camera_motion,
            "camera_file": (
                str(getattr(args, "camera_file", None))
                if getattr(args, "camera_file", None)
                else None
            ),
            "dexsim_lod": (
                str(args.dexsim_lod) if getattr(args, "dexsim_lod", None) else None
            ),
            "dexsim_compressed": (
                str(args.dexsim_compressed)
                if getattr(args, "dexsim_compressed", None)
                else None
            ),
            "variant_policy": (
                "Hybrid-Raytracing indirect off/on; Raytrace indirect off and quality-preset indirect on; IsaacSim full native GI and mesh-light sampling; shadows enabled; shared PLY, camera and bush positions; per-engine intensities/tone maps; output_srgb=True"
                if reference_engine == "none"
                else "DexSim flat, HLOD and bit-compressed splatting share the original PLY reference; Genesis uses the original PLY; IsaacSim is excluded"
            ),
            "lod_target_px": getattr(args, "lod_target_px", None),
            "lod_max_gaussians": getattr(args, "lod_max_gaussians", None),
            "profile_stages": False,
            "isaac_batch_api": getattr(args, "isaac_batch_api", None),
            "min_free_vram_mib": int(getattr(args, "min_free_vram_mib", 0) or 0),
            "vram_guard_engines": list(getattr(args, "vram_guard_engines", [])),
            "batch_memory_guard_engines": (
                ["isaacsim"] if getattr(args, "guard_batch_memory", True) else []
            ),
            "warmup": args.warmup,
            "measure": args.measure,
            "repeats": getattr(args, "repeats", 1),
            "resolution_policy": "preserve viewport aspect",
            "quality_reference": (
                "Visual review of matched relighting captures; no PSNR or SSIM"
                if reference_engine == "none"
                else f"{reference_name}, same raw PLY, same SH and camera matrices; RGB8 without color fitting"
            ),
        },
        "results": participants,
        "reference_results": references,
    }
    payload = public_payload(payload)
    for collection in ("results", "summary", "reference_results", "image_results"):
        if collection in payload:
            payload[collection] = [
                _publication_result_row(row) for row in payload[collection]
            ]
    _atomic_write_text(json_path, json.dumps(payload, indent=2) + "\n")
    _atomic_write_text(markdown_path, markdown_report(args, results))
    _atomic_write_text(
        html_path,
        generate_html_document(
            {**payload, "results": payload["summary"], "image_results": participants},
            source_label=json_path.name,
            artifact_root=json_path.parent,
        ),
    )
    rows = []
    for result in participants:
        row = {
            "engine": result.get("case_engine"),
            "status": result.get("status"),
            "camera_count": result.get("camera_count"),
        }
        row.update(result.get("metrics", {}))
        rows.append(row)
    fields = sorted({key for row in rows for key in row})
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return [json_path, csv_path, markdown_path, html_path]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    asset_group = parser.add_mutually_exclusive_group(required=True)
    asset_group.add_argument("--ply", type=Path)
    asset_group.add_argument(
        "--asset",
        help="Asset manifest ID, PLY path or directory; paths are supplied by the Bash launcher",
    )
    parser.add_argument("--asset-manifest", type=Path)
    parser.add_argument("--asset-root", type=Path)
    parser.add_argument(
        "--comparison", choices=("splatting", "relighting"), default="splatting"
    )
    parser.add_argument(
        "--dexsim-rt-mode", choices=("raw", "dlss-rr"), default="dlss-rr"
    )
    parser.add_argument(
        "--dexsim-output-srgb", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--relighting-rig", type=Path)
    parser.add_argument("--max-bounces", type=int, default=8)
    parser.add_argument("--capture-only", action="store_true")
    parser.add_argument(
        "--isaac-relighting-mdl",
        type=Path,
        help="Override the bundled GardenSHDiffuse.mdl (supports shared ambient fill)",
    )
    parser.add_argument(
        "--verify-isaac-emissive-transport",
        action="store_true",
        help="Add untimed single-camera emission off/on HDR controls after IsaacSim timing",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        help="Reuse matching completed relighting cells from this JSON",
    )
    parser.add_argument(
        "--guard-batch-memory",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Predict memory capacity for IsaacSim batches only; DexSim is never gated",
    )
    parser.add_argument("--batch-memory-reserve-mib", type=int, default=2048)
    parser.add_argument(
        "--quality-reference",
        type=canonical_engine,
        choices=("gsplat", "dexsim-splatting", "none"),
        default="gsplat",
        help="Reference for PSNR/SSIM; DexSim flat must be among the requested DexSim participants",
    )
    parser.add_argument("--engines", type=_engines, default=None)
    parser.add_argument("--cameras", type=_cameras, default=list(DEFAULT_CAMERAS))
    parser.add_argument(
        "--skip-engine-camera",
        type=_skip_engine_camera,
        action="append",
        default=[],
        metavar="ENGINE:COUNT",
        help=(
            "Skip one engine/camera-count cell family, repeatable "
            "(e.g. --skip-engine-camera isaacsim:32). Recorded in the report."
        ),
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=377)
    parser.add_argument("--fx", type=float, default=600.0)
    parser.add_argument("--fy", type=float, default=600.0)
    parser.add_argument("--warmup", type=int, default=64)
    parser.add_argument("--measure", type=int, default=120)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=1200)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument(
        "--min-free-vram-mib",
        type=int,
        default=0,
        help=(
            "Skip an IsaacSim cell when the GPU has less than this much free "
            "VRAM. DexSim cells are never gated."
        ),
    )
    parser.add_argument(
        "--vram-guard-engines",
        type=_engines,
        default=["isaacsim"],
        help="Only isaacsim is eligible for --min-free-vram-mib; other names are ignored.",
    )
    parser.add_argument(
        "--camera-motion", choices=("static", "orbit", "dolly"), default="static"
    )
    parser.add_argument(
        "--camera-file",
        type=Path,
        default=None,
        help="Calibrated viewport JSON supplied by the Bash launcher",
    )
    parser.add_argument("--dexsim-lod", type=Path, help="Precomputed HLOD sidecar")
    parser.add_argument(
        "--dexsim-compressed",
        type=Path,
        help="Flat .gsq bit-compressed asset; defaults to SOURCE.high.gsq for dexsim-bit-compressed",
    )
    parser.add_argument("--lod-target-px", type=float, default=1.0)
    parser.add_argument("--lod-max-gaussians", type=int, default=0)
    parser.add_argument(
        "--genesis-python",
        type=Path,
        default=Path(
            os.environ.get(
                "GENESIS_PYTHON",
                sys.executable,
            )
        ),
    )
    parser.add_argument(
        "--isaac-python",
        type=Path,
        default=Path(os.environ.get("ISAACSIM_PYTHON", sys.executable)),
    )
    parser.add_argument("--isaac-experience", type=Path)
    parser.add_argument(
        "--isaac-batch-api", choices=("tiled", "render-products"), default="tiled"
    )
    parser.add_argument(
        "--dexsim-renderer",
        choices=("offlinert", "fastrt", "hybrid"),
        default="offlinert",
    )
    parser.add_argument("--profile-stages", action="store_true")
    parser.add_argument(
        "--gsplat-root",
        type=Path,
        default=(
            Path(os.environ["GSPLAT_ROOT"]) if os.environ.get("GSPLAT_ROOT") else None
        ),
    )
    parser.add_argument("--gsplat-dependency-path", type=Path, default=None)
    parser.add_argument(
        "--torch-extensions-dir",
        type=Path,
        default=(
            Path(os.environ["TORCH_EXTENSIONS_DIR"])
            if os.environ.get("TORCH_EXTENSIONS_DIR")
            else None
        ),
    )
    parser.add_argument(
        "--gsplat-packed", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--cc", default=os.environ.get("GSPLAT_CC", "/usr/bin/gcc"))
    parser.add_argument("--cxx", default=os.environ.get("GSPLAT_CXX", "/usr/bin/g++"))
    parser.add_argument(
        "--ovrtx-source-root",
        type=Path,
        default=(
            Path(os.environ["OVRTX_SOURCE_ROOT"])
            if os.environ.get("OVRTX_SOURCE_ROOT")
            else None
        ),
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Result directory supplied by the Bash launcher"
    )
    parser.add_argument("--output-stem", default="")
    parser.add_argument(
        "--keep-going", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--verbose-child", action="store_true")
    parser.add_argument(
        "--capture-samples",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.output_dir is None:
        parser.error("--output-dir must be supplied by the Bash launcher")
    if (
        args.repeats < 1
        or args.measure < 1
        or args.warmup < 0
        or args.width < 1
        or args.height < 1
        or args.min_free_vram_mib < 0
        or args.max_bounces < 1
    ):
        raise SystemExit("invalid benchmark counts, resolution or VRAM guard")
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.torch_extensions_dir is None:
        args.torch_extensions_dir = args.output_dir / "scratch" / "torch_extensions"
    if not args.output_stem:
        args.output_stem = (
            f"gaussian_compare_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
    if args.camera_file:
        args.camera_file = args.camera_file.expanduser().resolve()
    if args.dexsim_lod:
        args.dexsim_lod = args.dexsim_lod.expanduser().absolute()
    try:
        _validate_variant_inputs(args)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    args._skipped_cells = [
        f"{engine}:{camera_count}" for engine, camera_count in args.skip_engine_camera
    ]
    unused_skips = [
        f"{engine}:{camera_count}"
        for engine, camera_count in args.skip_engine_camera
        if engine not in args.engines or camera_count not in args.cameras
    ]
    if unused_skips:
        print(
            f"warning: --skip-engine-camera {unused_skips} matches no requested cell",
            flush=True,
        )
    args._source_files = _source_file_hashes()
    results = _run_matrix(args)
    if args.verify_isaac_emissive_transport:
        from ...platforms.gaussian_splatting._isaac_emissive_transport import (
            verify_emissive_transport,
        )

        for row in results:
            if (
                row.get("case_engine") == "isaacsim"
                and row.get("status") == "ok"
                and row.get("camera_count") == 1
            ):
                previous = row.get("emissive_transport")
                if (
                    previous
                    and previous.get("verified")
                    and previous.get("fresh_processes")
                ):
                    continue
                if previous:
                    row["emissive_transport_previous"] = previous
                row["emissive_transport"] = verify_emissive_transport(
                    args,
                    frame_index=args.warmup + args.measure,
                    repeat=int(row.get("repeat", 0)),
                    max_bounces=(row.get("path_budgets") or {}).get(
                        "max_bounces", args.max_bounces
                    ),
                )
    if not args.capture_only:
        _add_scaling_metrics(results)
    _add_batch_quality(results, args.quality_reference)
    paths = _write_reports(args, results)
    print(markdown_report(args, results))
    for path in paths:
        print(f"Wrote {path}")
    return (
        0
        if all(
            result.get("status") in ("ok", "skipped", "unsupported")
            for result in results
        )
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
