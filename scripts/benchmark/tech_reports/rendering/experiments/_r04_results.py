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

"""CPU-only quality comparison and report rebuilding for R-04."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import numpy as np

__all__ = ["compare_pair", "quality_metrics", "summarize", "write_report"]

BACKENDS = ("dexsim", "isaaclab")
_PAIR_FIELDS = (
    "arenas",
    "quality",
    "mode",
    "repeat",
    "size",
    "warmup",
    "frames",
    "scene_profile",
    "gpu_uuid",
)


def quality_metrics(first: dict, second: dict) -> dict:
    """Compare display RGB and common valid depth one camera at a time."""
    a_rgb, b_rgb = first["rgb"], second["rgb"]
    a_depth, b_depth = first["depth"], second["depth"]
    if (
        a_rgb.shape != b_rgb.shape
        or a_rgb.shape[:-1] != a_depth.shape
        or a_depth.shape != b_depth.shape
        or a_rgb.dtype != np.uint8
        or b_rgb.dtype != np.uint8
    ):
        raise ValueError("R-04 quality outputs have different shapes or encodings")
    rgb_abs = rgb_sq = depth_abs = 0.0
    overlap = union = 0
    for index in range(len(a_rgb)):
        error = np.subtract(a_rgb[index], b_rgb[index], dtype=np.float32)
        rgb_abs += float(np.abs(error).sum(dtype=np.float64))
        rgb_sq += float(np.square(error).sum(dtype=np.float64))
        a, b = a_depth[index], b_depth[index]
        a_valid = np.isfinite(a) & (a > 0) & (a < 8)
        b_valid = np.isfinite(b) & (b > 0) & (b < 8)
        common = a_valid & b_valid
        depth_abs += float(np.abs(a[common].astype(np.float64) - b[common]).sum())
        overlap += int(common.sum())
        union += int((a_valid | b_valid).sum())
    if not overlap:
        raise ValueError("R-04 captures have no overlapping valid depth")
    mse = rgb_sq / a_rgb.size
    return {
        "rgb_mae": rgb_abs / a_rgb.size,
        "rgb_rmse": math.sqrt(mse),
        "rgb_psnr_db": 10 * math.log10(255**2 / mse) if mse else None,
        "rgb_identical": mse == 0,
        "depth_mae_m": depth_abs / overlap,
        "depth_mask_iou": overlap / union,
    }


def compare_pair(root: Path, pair_id: str, first_case: dict, second_case: dict) -> dict:
    """Validate matched inputs and write a few representative paired views."""
    from PIL import Image

    # Preserve DexSim then Isaac Lab in the comparison image.
    cases = sorted((first_case, second_case), key=lambda case: case["backend"])
    if tuple(case["backend"] for case in cases) != BACKENDS:
        raise ValueError("An R-04 pair needs one worker from each engine")
    first, second = [_read_result(root, case) for case in cases]
    if (
        any(first["config"][key] != second["config"][key] for key in _PAIR_FIELDS)
        or first["workload"] != second["workload"]
    ):
        raise ValueError("R-04 pair has different inputs or measurement conditions")
    paths = [
        root / case["directory"] / run["frames_path"]
        for case, run in zip(cases, (first, second), strict=True)
    ]
    with (
        np.load(paths[0], allow_pickle=False) as a,
        np.load(paths[1], allow_pickle=False) as b,
    ):
        for name in ("camera_poses", "intrinsics", "body_poses"):
            left, right = a[name], b[name]
            if left.shape != right.shape:
                raise ValueError(f"R-04 quality capture differs in {name} shape")
            if name == "body_poses":
                flip = (left[:, :4] * right[:, :4]).sum(axis=1) < 0
                right[flip, :4] *= -1
            if not np.allclose(left, right, atol=0.001, rtol=0):
                error = float(np.max(np.abs(left - right)))
                raise ValueError(
                    f"R-04 quality capture differs in {name}: max delta {error:.6g}"
                )
        images = (a["rgb"], b["rgb"])
        metrics = quality_metrics(
            {"rgb": images[0], "depth": a["depth"]},
            {"rgb": images[1], "depth": b["depth"]},
        )
        count, height, width, _ = images[0].shape
        views = sorted({0, count // 2, count - 1})
        image_file = Path(f"{pair_id}-quality") / "quality.png"
        (root / image_file).parent.mkdir(exist_ok=True)
        canvas = Image.new("RGB", (width * len(views), height * 2))
        for row, values in enumerate(images):
            for column, index in enumerate(views):
                canvas.paste(
                    Image.fromarray(values[index]), (column * width, row * height)
                )
        canvas.save(root / image_file)

    return {
        "id": pair_id,
        "arenas": first["config"]["arenas"],
        "quality": first["config"]["quality"],
        "mode": first["config"]["mode"],
        "repeat": first["config"]["repeat"],
        "image": image_file.as_posix(),
        "view_indices": views,
        **metrics,
    }


def _read_result(root: Path, case: dict) -> dict:
    return json.loads(
        (root / case["directory"] / "result.json").read_text(encoding="utf-8")
    )


def _sample_summary(run: dict, arenas: int) -> dict:
    samples = np.asarray(run["samples_s"])
    if (
        samples.shape != (run["config"]["frames"], 3)
        or not np.isfinite(samples).all()
        or np.any(samples[:, 2] <= 0)
    ):
        raise ValueError("Invalid or incomplete R-04 latency samples")
    batch_rate = len(samples) / float(samples[:, 2].sum())
    medians = np.median(samples, axis=0)
    telemetry = run["telemetry_summary"]
    return {
        "batch_per_s": batch_rate,
        "camera_frames_per_s": batch_rate * arenas,
        "physics_p50_ms": float(medians[0] * 1000),
        "render_p50_ms": float(medians[1] * 1000),
        "total_p50_ms": float(medians[2] * 1000),
        "total_p95_ms": float(np.percentile(samples[:, 2], 95) * 1000),
        "device_peak_mib": telemetry["device_peak_mib"],
        "device_delta_mib": telemetry["device_delta_mib"],
        "rss_delta_mib": telemetry["rss_delta_mib"],
        "gpu_mean_percent": telemetry["gpu_mean_percent"],
    }


def _aggregate(samples: list[dict]) -> dict:
    if not samples:
        return {}
    output = {}
    for metric in samples[0]:
        values = [sample[metric] for sample in samples if sample[metric] is not None]
        if values:
            output[metric] = (
                max(values)
                if metric == "device_peak_mib"
                else statistics.median(values)
            )
    return output


def summarize(root: Path, report: dict) -> list[dict]:
    """Aggregate repeated runs and qualify a speedup only for complete pairs."""
    groups: dict[tuple, dict[str, list[dict]]] = {}
    for case in report["cases"]:
        key = (case["arenas"], case["quality"], case["mode"])
        groups.setdefault(key, {backend: [] for backend in BACKENDS})[
            case["backend"]
        ].append(case)
    rows = []
    for (arenas, quality, mode), group in groups.items():
        paired_repeats = {
            pair["repeat"]
            for pair in report["pairs"]
            if (pair["arenas"], pair["quality"], pair["mode"])
            == (arenas, quality, mode)
        }
        row = {
            "arenas": arenas,
            "quality": quality,
            "mode": mode,
            "qualified_pairs": len(paired_repeats),
        }
        for backend, cases in group.items():
            selected = [case for case in cases if case["status"] == "success"]
            metrics = _aggregate(
                [_sample_summary(_read_result(root, case), arenas) for case in selected]
            )
            row[backend] = {
                **metrics,
                "successful_repeats": len(selected),
                "planned_repeats": len(cases),
            }
        row["speedup"] = None
        if len(paired_repeats) >= 3 and all(
            {case["repeat"] for case in group[backend] if case["status"] == "success"}
            == paired_repeats
            and len(group[backend]) == len(paired_repeats)
            for backend in BACKENDS
        ):
            row["speedup"] = (
                row["dexsim"]["batch_per_s"] / row["isaaclab"]["batch_per_s"]
            )
        rows.append(row)
    return rows


def _number(value: float | None) -> str:
    return f"{value:.3f}" if value is not None else "N/A"


def write_report(root: Path, report: dict) -> Path:
    """Write the benchmark's single Markdown report from saved measurements."""
    from scripts.benchmark.rendering.offscreen_denoising import write_markdown_report

    performance = []
    for group in summarize(root, report):
        for backend in BACKENDS:
            metrics = group[backend]
            performance.append(
                {
                    "arenas": group["arenas"],
                    "quality": group["quality"],
                    "mode": group["mode"],
                    "engine": backend,
                    "valid / planned": f'{metrics["successful_repeats"]}/{metrics["planned_repeats"]}',
                    "physics_ms": _number(metrics.get("physics_p50_ms")),
                    "render_ms": _number(metrics.get("render_p50_ms")),
                    "cost_time_ms": _number(metrics.get("total_p50_ms")),
                    "p95_ms": _number(metrics.get("total_p95_ms")),
                    "batch/s": _number(metrics.get("batch_per_s")),
                    "camera-frames/s": _number(metrics.get("camera_frames_per_s")),
                    "cpu_delta_mib": _number(metrics.get("rss_delta_mib")),
                    "device_delta_mib": _number(metrics.get("device_delta_mib")),
                    "peak_device_mib": _number(metrics.get("device_peak_mib")),
                    "GPU use (%)": _number(metrics.get("gpu_mean_percent")),
                    "DexSim / Isaac Lab": (
                        _number(group["speedup"]) if backend == "dexsim" else "—"
                    ),
                }
            )
    quality = [
        {
            "pair": pair["id"],
            "status": "validated",
            "RGB MAE": _number(pair["rgb_mae"]),
            "RGB RMSE": _number(pair["rgb_rmse"]),
            "PSNR dB": (
                "identical" if pair["rgb_identical"] else _number(pair["rgb_psnr_db"])
            ),
            "depth MAE mm": _number(1000 * pair["depth_mae_m"]),
            "depth IoU": _number(pair["depth_mask_iou"]),
            "image": f'[views]({pair["image"]})',
        }
        for pair in report["pairs"]
    ]
    completed_pairs = {pair["id"] for pair in report["pairs"]}
    for case in report["cases"]:
        if case["pair_id"] not in completed_pairs and case["backend"] == "dexsim":
            quality.append(
                {
                    "pair": case["pair_id"],
                    "status": "incomplete",
                    "RGB MAE": "N/A",
                    "RGB RMSE": "N/A",
                    "PSNR dB": "N/A",
                    "depth MAE mm": "N/A",
                    "depth IoU": "N/A",
                    "image": "—",
                }
            )

    leaderboard = []
    for backend in BACKENDS:
        cases = [case for case in report["cases"] if case["backend"] == backend]
        passed = sum(case["status"] == "success" for case in cases)
        leaderboard.append(
            {
                "engine": backend,
                "valid": passed,
                "planned": len(cases),
                "success_rate": f"{passed / len(cases):.1%}" if cases else "N/A",
            }
        )
    leaderboard.sort(key=lambda row: row["valid"], reverse=True)
    notes = [
        "One RGBD exposure is one camera frame. A batch contains one exposure per arena.",
        "Throughput is timed frames divided by the sum of completed-frame wall time. "
        "Reported latency and throughput aggregate independent repeats by the median.",
        "The GPU-completed render interval includes Isaac Lab RTX camera delivery and "
        "CUDA sRGB conversion. The DexSim interval uses the blocking native CameraGroup.",
        "Device memory includes desktop use and is sampled during measurement. CPU RSS "
        "delta uses the first and last samples. N/A denotes insufficient instrumentation.",
        "RGB and depth differences are diagnostics. Materials, lights, and effective "
        "internal shading dimensions are renderer-specific.",
        "The leaderboard ranks verified execution coverage over planned runs.",
    ]
    if report.get("error"):
        notes.append(
            f'Run ended with `{report["error"]}`. See worker evidence for details.'
        )
    warnings = sorted(
        {
            warning
            for case in report["cases"]
            for warning in case.get("renderer_warnings", [])
        }
    )
    notes.extend(f"Renderer diagnostic: {warning}" for warning in warnings)
    return write_markdown_report(
        output_path=root / "report.md",
        perf_rows=performance,
        metric_rows=quality,
        leaderboard_rows=leaderboard,
        settings={
            **report["settings"],
            "benchmark": "R-04",
            "status": report["status"],
            "gpu": report.get("gpu", {}).get("name"),
            "asset_revision": report.get("assets", {}).get("revision"),
            "source": "comparison.json",
        },
        notes=notes,
    )
