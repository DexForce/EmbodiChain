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

"""Generate a self-contained HTML report from a 3DGS comparison JSON file."""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Sequence
from ._gaussian_comparison_modes import (
    RELIGHTING_ENGINES,
    canonical_engine,
    report_payload,
)

ENGINE_NAMES = {
    "dexsim-splatting": "DexSim · splatting",
    "dexsim-hybrid-raytracing": "Hybrid-Raytracing · indirect off",
    "dexsim-hybrid-raytracing-indirect": "Hybrid-Raytracing · indirect on",
    "dexsim-raytrace": "Raytrace · indirect off",
    "dexsim-raytrace-quality": "Raytrace · indirect on",
    "dexsim-hlod": "DexSim · HLOD",
    "dexsim-bit-compressed": "DexSim · Bit compression",
    "gsplat": "gsplat",
    "genesis-nyx": "Genesis",
    "isaacsim": "IsaacSim",
    "ovrtx": "OVRTX",
}
ENGINE_COLORS = {
    "dexsim-splatting": "#70d89d",
    "dexsim-hybrid-raytracing": "#3ac9a8",
    "dexsim-hybrid-raytracing-indirect": "#76d784",
    "dexsim-raytrace": "#ffbd69",
    "dexsim-raytrace-quality": "#e8a4ff",
    "dexsim-hlod": "#3ac9a8",
    "dexsim-bit-compressed": "#a3dc6d",
    "gsplat": "#ffbd69",
    "genesis-nyx": "#a98cff",
    "isaacsim": "#6ba9ff",
    "ovrtx": "#e88cff",
}
# Participant order followed by the quality reference in the image gallery.
ENGINE_ORDER = (
    "dexsim-splatting",
    "dexsim-hlod",
    "dexsim-bit-compressed",
    *RELIGHTING_ENGINES,
    "genesis-nyx",
    "gsplat",
    "ovrtx",
)

ENGINE_DASHES = {
    "dexsim-hlod": "7 4",
    "dexsim-bit-compressed": "2 4",
    "dexsim-hybrid-raytracing-indirect": "7 4",
    "dexsim-raytrace-quality": "2 3",
}


def _escape(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _number(value: Any, digits: int = 2, suffix: str = "") -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return _escape(value)
    if not math.isfinite(number):
        return "∞" if number > 0 else "—"
    return f"{number:,.{digits}f}{suffix}"


def _engine_name(result: Mapping[str, Any]) -> str:
    key = canonical_engine(
        str(result.get("case_engine") or result.get("engine") or "unknown")
    )
    name = ENGINE_NAMES.get(key, key)
    tier = (result.get("compression") or {}).get("tier")
    if key == "dexsim-bit-compressed" and tier:
        name += f" ({str(tier).capitalize()})"
    return name


def _valid_results(results: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [result for result in results if result.get("status") == "ok"]


def _metric(result: Mapping[str, Any], key: str) -> float | None:
    value = result.get("metrics", {}).get(key)
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _top_level_number(result: Mapping[str, Any], key: str) -> float | None:
    value = result.get(key)
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _svg_chart(
    results: Sequence[Mapping[str, Any]],
    value_of: Callable[[Mapping[str, Any]], float | None],
    title: str,
    y_label: str,
) -> str:
    series: Dict[str, list[tuple[int, float]]] = {}
    for result in _valid_results(results):
        value = value_of(result)
        if value is None:
            continue
        engine = str(result.get("case_engine") or result.get("engine") or "unknown")
        cameras = int(result.get("camera_count", 0))
        if cameras > 0:
            series.setdefault(engine, []).append((cameras, value))

    if not series:
        return (
            '<section class="panel chart-panel">'
            f"<h2>{_escape(title)}</h2>"
            '<p class="empty">No compatible measurements in this result.</p>'
            "</section>"
        )

    cameras = sorted({camera for points in series.values() for camera, _ in points})
    values = [value for points in series.values() for _, value in points]
    max_value = max(values) if values else 1.0
    if max_value <= 0.0:
        max_value = 1.0

    width, height = 920, 350
    legend_columns = 3
    legend_rows = math.ceil(len(series) / legend_columns)
    left, right, top, bottom = 72, 24, 30 + 22 * (legend_rows - 1), 62
    plot_width = width - left - right
    plot_height = height - top - bottom

    def x_position(camera: int) -> float:
        if len(cameras) == 1:
            return left + plot_width * 0.5
        return left + cameras.index(camera) * plot_width / (len(cameras) - 1)

    def y_position(value: float) -> float:
        return top + plot_height * (1.0 - value / max_value)

    elements = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{_escape(title)}">',
        '<g class="grid">',
    ]
    for index in range(5):
        fraction = index / 4.0
        y = top + plot_height * fraction
        label_value = max_value * (1.0 - fraction)
        elements.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{width-right}" ' f'y2="{y:.2f}" />'
        )
        elements.append(
            f'<text x="{left-12}" y="{y+4:.2f}" text-anchor="end">'
            f"{_escape(_number(label_value, 1))}</text>"
        )
    elements.append("</g>")

    for camera in cameras:
        x = x_position(camera)
        elements.append(
            f'<text class="axis-label" x="{x:.2f}" y="{height-30}" '
            f'text-anchor="middle">{camera}</text>'
        )
    elements.extend(
        (
            f'<text class="axis-title" x="{left + plot_width/2:.2f}" '
            f'y="{height-7}" text-anchor="middle">Cameras</text>',
            f'<text class="axis-title" transform="translate(18 '
            f'{top + plot_height/2:.2f}) rotate(-90)" text-anchor="middle">'
            f"{_escape(y_label)}</text>",
        )
    )

    for engine_index, (engine, points) in enumerate(
        sorted(series.items(), key=lambda item: _engine_rank({"case_engine": item[0]}))
    ):
        color = ENGINE_COLORS.get(engine, "#d4d8e3")
        dash = ENGINE_DASHES.get(engine, "")
        dash_attribute = f' stroke-dasharray="{dash}"' if dash else ""
        sorted_points = sorted(points)
        points_attr = " ".join(
            f"{x_position(camera):.2f},{y_position(value):.2f}"
            for camera, value in sorted_points
        )
        if len(sorted_points) > 1:
            elements.append(
                f'<polyline class="series" stroke="{color}"{dash_attribute} points="{points_attr}" />'
            )
        for camera, value in sorted_points:
            x, y = x_position(camera), y_position(value)
            elements.append(
                f'<circle class="point" fill="{color}" cx="{x:.2f}" '
                f'cy="{y:.2f}" r="5"><title>{_escape(_engine_name({"case_engine": engine}))}: '
                f"{camera} cameras, {_escape(_number(value, 2))}</title></circle>"
            )
        legend_x = left + (engine_index % legend_columns) * plot_width / legend_columns
        legend_y = 18 + (engine_index // legend_columns) * 22
        elements.extend(
            (
                f'<line class="legend-line" stroke="{color}"{dash_attribute} x1="{legend_x}" '
                f'y1="{legend_y}" x2="{legend_x+24}" y2="{legend_y}" />',
                f'<text class="legend" x="{legend_x+31}" y="{legend_y+4}">'
                f'{_escape(_engine_name({"case_engine": engine}))}</text>',
            )
        )
    elements.append("</svg>")
    return (
        '<section class="panel chart-panel">'
        f"<h2>{_escape(title)}</h2>" + "".join(elements) + "</section>"
    )


def _engine_key(result: Mapping[str, Any]) -> str:
    return canonical_engine(
        str(result.get("case_engine") or result.get("engine") or "unknown")
    )


def _engine_rank(result: Mapping[str, Any]) -> int:
    key = _engine_key(result)
    return ENGINE_ORDER.index(key) if key in ENGINE_ORDER else len(ENGINE_ORDER)


def _participants(results: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Keep gsplat exclusively as an image-quality reference, including old JSON."""
    return [result for result in results if _engine_key(result) != "gsplat"]


def _row_start(result: Mapping[str, Any], counts: dict[str, int]) -> str:
    """Alternate each renderer's tint independently, keeping DexSim modes together."""
    engine = _engine_key(result)
    family = "dexsim" if engine.startswith("dexsim-") else engine
    count = counts.get(family, 0)
    counts[family] = count + 1
    classes = ["engine-row"]
    if family in ("dexsim", "isaacsim", "genesis-nyx", "gsplat", "ovrtx"):
        classes.append(f"engine-{family}")
    if count % 2 == 0:
        classes.append("tinted")
    if result.get("status") not in ("ok", "not measured"):
        classes.append("failed")
    return f'<tr class="{" ".join(classes)}">'


def _quality_cells(result: Mapping[str, Any]) -> str:
    quality = result.get("quality") or {}
    if (
        _engine_key(result)
        in ("gsplat", "isaacsim", "dexsim-raytrace", "dexsim-hybrid-raytracing")
        or quality.get("status") != "measured"
    ):
        return '<td class="quality-start">—</td><td>—</td><td>—</td>'
    psnr = (
        "∞ (exact)"
        if quality.get("exact_match")
        else _number(quality.get("psnr_db"), 2)
    )
    return (
        f'<td class="quality-start">{psnr}</td>'
        f"<td>{_number(quality.get('ssim'), 4)}</td>"
        f"<td>{'∞ (exact)' if quality.get('exact_match') else _number(quality.get('worst_camera_psnr_db'), 2)}</td>"
    )


def _efficiency_rows(
    results: Sequence[Mapping[str, Any]],
    skipped_cells: Sequence[Any],
    *,
    show_quality: bool = True,
) -> str:
    """Render one merged table; skipped cells are explicit rather than silent."""
    entries: list[Mapping[str, Any]] = list(results)
    measured_cells = {
        (_engine_key(result), int(result.get("camera_count", 0))) for result in results
    }
    for raw in skipped_cells:
        engine, _, count_text = str(raw).partition(":")
        if engine == "gsplat":
            continue
        try:
            camera_count = int(count_text)
        except ValueError:
            continue
        if (engine, camera_count) in measured_cells:
            continue
        core_dump = engine == "isaacsim"
        label = "not run" if core_dump else "skipped"
        reason = (
            f"not run: IsaacSim {camera_count}-camera batch is known to be unstable on this host"
            if core_dump
            else "not run: cell excluded by --skip-engine-camera"
        )
        entries.append(
            {
                "case_engine": engine,
                "camera_count": camera_count,
                "status": label,
                "reason": reason,
            }
        )
    entries.sort(
        key=lambda item: (_engine_rank(item), int(item.get("camera_count", 0)))
    )
    rows = []
    stripe_counts: dict[str, int] = {}
    for result in entries:
        prefix = (
            _row_start(result, stripe_counts)
            + f'<td><span class="engine-dot" style="background:{ENGINE_COLORS.get(_engine_key(result), "#d4d8e3")}"></span>'
            + f"{_escape(_engine_name(result))}</td>"
            + f'<td>{_escape(result.get("camera_count", "—"))}</td>'
        )
        status = str(result.get("status", "unknown"))
        if status != "ok":
            error = str(
                result.get("reason")
                or result.get("error_log_tail")
                or "benchmark failed"
            )[-600:]
            rows.append(
                prefix
                + f'<td colspan="{12 if show_quality else 9}"><span class="status {"pending" if status == "not measured" else "failed"}">{_escape(status)}</span> '
                + f'<span class="failure-message">{_escape(error)}</span></td></tr>'
            )
            continue
        metrics = result.get("metrics", {})
        rows.append(
            prefix
            + f'<td>{_number(metrics.get("mean_ms"), 3)}</td>'
            + f'<td>{_number(metrics.get("p95_ms"), 3)}</td>'
            + f'<td>{_number(metrics.get("batch_fps"), 1)}</td>'
            + f'<td>{_number(metrics.get("views_per_second"), 1)}</td>'
            + f'<td>{_number(metrics.get("megapixels_per_second"), 1)}</td>'
            + f'<td>{_number(metrics.get("throughput_scaling_vs_1_camera"), 2, "x")}</td>'
            + f'<td>{_number(metrics.get("estimated_parallel_efficiency"), 3)}</td>'
            + f'<td>{_number(result.get("sampled_process_peak_mib", result.get("process_memory_after_warmup_mib")), 0)}</td>'
            + f'<td>{_number(result.get("first_frame_ms"), 2)}</td>'
            + (_quality_cells(result) if show_quality else "")
            + "</tr>"
        )
    return "".join(rows)


def _efficiency_table(
    results: Sequence[Mapping[str, Any]], configuration: Mapping[str, Any]
) -> str:
    skipped_cells = [str(cell) for cell in (configuration.get("skipped_cells") or [])]
    show_quality = configuration.get("comparison", "splatting") == "splatting"
    scaling_note = (
        "The Garden preset repeats the recorded camera across independent slots to isolate batch-size scaling."
        if configuration.get("camera_workload") == "repeated-recorded-view"
        else "Different viewport workloads make efficiency an estimate relative to repeating view 0."
    )
    quality_headers = (
        '<th class="quality-start">Pooled PSNR dB</th><th>SSIM</th><th>Worst camera PSNR dB</th>'
        if show_quality
        else ""
    )
    reference = configuration.get("reference_engine", "gsplat")
    reference_name = "DexSim flat" if reference == "dexsim-splatting" else "gsplat"
    reference_note = (
        "DexSim flat remains a timed participant; its self-comparison is exact."
        if reference == "dexsim-splatting"
        else "gsplat is the reference."
    )
    isaac_skip_counts = sorted(
        int(cell.split(":", 1)[1])
        for cell in skipped_cells
        if cell.startswith("isaacsim:") and cell.split(":", 1)[1].isdigit()
    )
    core_dump_note = (
        '<p class="section-note">IsaacSim '
        + "/".join(str(count) for count in isaac_skip_counts)
        + "-camera cells are not executed: this host core-dumps at those batch "
        "sizes, so they are shown as <strong>not run</strong>.</p>"
        if isaac_skip_counts
        else ""
    )
    return f"""
    <section class="panel table-panel">
      <div class="section-heading">
        <h2>Render Efficiency</h2>
        <span class="section-note">Synchronized batch completion</span>
      </div>
      <div class="table-scroll">
        <table>
          <thead><tr>
            <th>Renderer</th><th>Cameras</th><th>Mean ms</th><th>P95 ms</th>
            <th>Batch FPS</th><th>Views/s</th><th>MPixel/s</th><th>Throughput scaling</th>
            <th>Estimated efficiency</th><th>Peak VRAM MiB</th><th>First frame ms</th>
            {quality_headers}
          </tr></thead>
          <tbody>{_efficiency_rows(results, skipped_cells, show_quality=show_quality)}</tbody>
        </table>
      </div>
      <p class="section-note">{_escape(scaling_note)} First-frame cost can include lazy compilation and loading; caches are reused.</p>
      {f'<p class="section-note">PSNR and SSIM compare splatting against {_escape(reference_name)} using the same scene and calibrated cameras, without image registration or color fitting. These measure reference agreement, not photographic reconstruction accuracy. {_escape(reference_note)}</p>' if show_quality else '<p class="section-note">Gaussian indirect lighting varies by case. Shadow controls stay enabled for meshes, lights and Gaussian fields. Quality uses matched captures without PSNR or SSIM.</p>'}
      {core_dump_note}
    </section>
    """


def _sample_table(results: Sequence[Mapping[str, Any]]) -> str:
    rows = []
    stripe_counts: dict[str, int] = {}
    for result in sorted(
        results, key=lambda item: (_engine_rank(item), int(item.get("camera_count", 0)))
    ):
        validation = result.get("sample_validation")
        if not validation:
            continue
        psnr = validation.get("psnr_db")
        rows.append(
            _row_start(result, stripe_counts)
            + f"<td>{_escape(_engine_name(result))}</td>"
            f"<td>{_escape(validation.get('reference_engine', '—'))}</td>"
            f"<td>{_number(validation.get('mae_rgba8'), 3)}</td>"
            f"<td>{_number(psnr, 2, ' dB')}</td>"
            f"<td><code>{_escape(str(validation.get('sha256', '—'))[:16])}</code></td>"
            "</tr>"
        )
    if not rows:
        return ""
    return f"""
    <section class="panel table-panel">
      <div class="section-heading"><h2>Aligned sample sanity check</h2>
        <span class="section-note">Content/framing check, not a cross-tone-map quality ranking</span>
      </div>
      <div class="table-scroll"><table>
        <thead><tr><th>Renderer</th><th>Reference</th><th>MAE / 255</th>
          <th>PSNR</th><th>Sample SHA-256</th></tr></thead>
        <tbody>{''.join(rows)}</tbody>
      </table></div>
    </section>
    """


def _camera_wall_png(
    result: Mapping[str, Any],
    artifact_root: Path | None,
    *,
    allow_sample: bool = True,
    single_view: bool = False,
    camera_index: int = 0,
) -> tuple[bytes, int] | None:
    """Render one requested view, or pack up to 32 views into an 8×4 wall."""

    def artifact_path(key: str) -> Path | None:
        value = result.get(key)
        if not value:
            return None
        path = Path(str(value)).expanduser()
        if not path.is_absolute() and artifact_root is not None:
            path = artifact_root / path
        return path

    try:
        import numpy as np
        from PIL import Image, ImageDraw
    except ImportError:
        return None

    frames = None
    capture = artifact_path("capture_output")
    if capture is not None:
        try:
            batch = np.load(capture, mmap_mode="r", allow_pickle=False)
            if (
                batch.ndim == 4
                and batch.shape[0] > 0
                and batch.shape[1] > 0
                and batch.shape[2] > 0
                and batch.shape[-1] in (3, 4)
                and batch.dtype == np.uint8
                and batch.shape[0] == int(result.get("camera_count", batch.shape[0]))
            ):
                if single_view:
                    if camera_index < 0 or camera_index >= batch.shape[0]:
                        return None
                    frames = batch[camera_index : camera_index + 1, ..., :3]
                else:
                    frames = batch[:32, ..., :3]
        except (OSError, TypeError, ValueError):
            pass
    if frames is None and allow_sample and (not single_view or camera_index == 0):
        sample = artifact_path("sample_output")
        if sample is not None:
            try:
                with Image.open(sample) as image:
                    frames = np.asarray(image.convert("RGB"))[None, ...]
            except (OSError, TypeError, ValueError):
                pass
    if frames is None:
        return None

    count, height, width, _ = frames.shape
    columns, rows = (1, 1) if single_view else (8, 4)
    slots = columns * rows
    count = min(count, slots)
    tile_width = min(width, 1920 if single_view else 320)
    tile_height = max(1, (height * tile_width + width // 2) // width)
    label_height = 24
    cell_height = tile_height + label_height
    wall = Image.new("RGB", (columns * tile_width, rows * cell_height), (0, 0, 0))
    draw = ImageDraw.Draw(wall)
    for index in range(slots):
        row, column = divmod(index, columns)
        x, y = column * tile_width, row * cell_height
        available = index < count
        draw.text(
            (x + 4, y + 4),
            f"Camera {(camera_index if single_view else index):02d}"
            + ("" if available else " - missing"),
            fill=(120, 255, 120) if available else (140, 140, 140),
        )
        if available:
            tile = Image.fromarray(np.ascontiguousarray(frames[index]))
            if tile.size != (tile_width, tile_height):
                tile = tile.resize((tile_width, tile_height), Image.Resampling.LANCZOS)
            wall.paste(tile, (x, y + label_height))
    try:
        stream = io.BytesIO()
        wall.save(stream, format="PNG", compress_level=3)
        return stream.getvalue(), count
    except (OSError, ValueError):
        return None


def _blank_png(width: int, height: int) -> bytes:
    """Return a neutral blank image so failed cases keep a stable layout."""
    try:
        from PIL import Image
    except ImportError:
        return b""
    stream = io.BytesIO()
    Image.new("RGB", (max(1, width), max(1, height)), (10, 10, 10)).save(
        stream, format="PNG", compress_level=1
    )
    return stream.getvalue()


def _image_gallery(
    results: Sequence[Mapping[str, Any]],
    artifact_root: Path | None,
    reference_engine: str = "gsplat",
    single_view: bool = False,
    preview_captures: Mapping[str, Path] | None = None,
    *,
    camera_index: int = 0,
    layout: str = "stacked",
) -> str:
    """Embed one-view reports, 32-view batch walls, or university preview walls."""
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for result in results:
        grouped.setdefault(_engine_key(result), []).append(result)
    preview_captures = preview_captures or {}
    engine_keys = sorted(
        set(grouped) | set(preview_captures),
        key=lambda key: _engine_rank({"case_engine": key}),
    )
    if layout == "square":
        slots = ["dexsim-splatting", "dexsim-hlod", "genesis-nyx", "gsplat"]
        engine_keys = slots + [engine for engine in engine_keys if engine not in slots]
    preview_used_any = False
    figures: dict[str, str] = {}
    for engine in engine_keys:
        candidates = sorted(
            grouped.get(engine, []),
            key=lambda result: (
                -min(int(result.get("camera_count", 0)), 32),
                int(result.get("repeat", 0)),
            ),
        )
        selected: Mapping[str, Any] | None = candidates[0] if candidates else None
        png = None
        captured_count = 0
        preview_used = False
        preview_path = preview_captures.get(engine)
        if preview_path is not None:
            preview_result: Mapping[str, Any] = {
                "status": "ok",
                "case_engine": engine,
                "camera_count": 32,
                "repeat": 0,
                "capture_output": str(preview_path),
            }
            wall = _camera_wall_png(preview_result, None)
            if wall is not None:
                png, captured_count = wall
                selected = preview_result
                preview_used = True
                preview_used_any = True
        if not preview_used:
            # A camera-0 PNG from a larger failed/missing batch must not displace
            # a complete smaller NPY capture. Never fill absent views with duplicates.
            for allow_sample in (False, True):
                for candidate in candidates:
                    if candidate.get("status") != "ok":
                        continue
                    wall = _camera_wall_png(
                        candidate,
                        artifact_root,
                        allow_sample=allow_sample,
                        single_view=single_view,
                        camera_index=camera_index,
                    )
                    if wall is not None:
                        png, captured_count = wall
                        selected = candidate
                        break
                if png is not None:
                    break
        if selected is None:
            if layout == "square":
                figures[engine] = (
                    f'<figure class="render-sample" data-engine="{_escape(engine)}">'
                    f"<h3>{_escape(ENGINE_NAMES.get(engine, engine))}</h3>"
                    '<div class="image-missing render-placeholder">'
                    "Not measured for this scene</div>"
                    "<figcaption>No saved benchmark result for this renderer and scene."
                    "</figcaption></figure>"
                )
            continue
        name = _engine_name(selected)
        reference = engine == reference_engine and not preview_used
        label = (
            "DexSim flat" if reference and engine == "dexsim-splatting" else name
        ) + (" · PSNR reference" if reference else "")
        if preview_used:
            view_layout = "32-view preview wall · 8×4"
            detail = (
                view_layout
                + " · university camera file · separate from the timed benchmark"
            )
        else:
            view_layout = (
                f"Single camera · view {camera_index}"
                if single_view
                else f"8×4 camera wall · {captured_count}/32 views"
            )
            detail = (
                view_layout + f" · {selected.get('camera_count', '—')}-camera batch"
                f" · repeat {selected.get('repeat', 0)}"
            )
        if engine == "dexsim-raytrace-quality":
            detail += " · quality preset (16 bounces, 1 SPP)"
        has_image = png is not None
        if not has_image:
            blank_width, blank_height = (640, 360) if single_view else (2560, 816)
            png = _blank_png(blank_width, blank_height)
            detail += " · image unavailable (failed or missing capture)"
        image_class = "" if has_image else ' class="image-blank"'
        image = (
            f'<img{image_class} loading="lazy" src="data:image/png;base64,'
            + base64.b64encode(png).decode("ascii")
            + f'" alt="{_escape(label)} render, {_escape(detail)}">'
        )
        caption = (
            (
                "Original scene · image-quality reference and timed performance participant."
                if engine == "dexsim-splatting"
                else "Original scene · image-quality reference only; excluded from performance results."
            )
            if reference
            else ""
        )
        if preview_used:
            caption = (
                "University 32-view preview rendered in small camera groups; "
                "not the timed 1-camera benchmark capture."
            )
        reference_failure = ""
        if reference:
            failed = [
                candidate for candidate in candidates if candidate.get("status") != "ok"
            ]
            if failed:
                first = failed[0]
                reason = str(
                    first.get("reason")
                    or first.get("error_log_tail")
                    or "reference render did not complete"
                )[-600:]
                reference_failure = (
                    f"Quality reference incomplete: {len(failed)} failed case(s). "
                    f"c{first.get('camera_count', '—')} r{first.get('repeat', 0)}: {reason}"
                )
        figures[engine] = (
            f'<figure class="render-sample" data-engine="{_escape(engine)}">'
            f"<h3>{_escape(label)}</h3>{image}"
            f"<figcaption>{_escape(detail)}"
            + (
                f" · {32 - captured_count} missing views shown black"
                if (
                    not preview_used
                    and not single_view
                    and png is not None
                    and captured_count < 32
                )
                else ""
            )
            + (f"<br>{_escape(caption)}" if caption else "")
            + (
                f'<br><span class="status failed">{_escape(reference_failure)}</span>'
                if reference_failure
                else ""
            )
            + "</figcaption></figure>"
        )
    if not figures:
        return ""
    if single_view:
        note = (
            "One requested camera per renderer, using its first completed repeat. "
            "Images are scaled only for display, outside render timing and quality measurement."
        )
    else:
        note = (
            "Eight columns × four rows in saved camera-file order, views 0–31 from left to right "
            "and top to bottom. The largest available batch and its first completed repeat are "
            "used; missing views stay black. Images are scaled only for this wall, outside "
            "render timing and quality measurement."
        )
    if preview_used_any:
        note += (
            " DexSim flat and HLOD use the University 32-view preview walls when available; "
            "those previews are rendered separately and do not replace the timed benchmark cells."
        )
    if layout == "relighting-pairs":
        groups = []
        remaining = dict(figures)
        for pipeline, pair in (
            (
                "hybrid-raytracing",
                ("dexsim-hybrid-raytracing", "dexsim-hybrid-raytracing-indirect"),
            ),
            ("raytrace", ("dexsim-raytrace", "dexsim-raytrace-quality")),
        ):
            cards = "".join(remaining.pop(engine, "") for engine in pair)
            if cards:
                groups.append(
                    f'<div class="relighting-pair" data-pipeline="{pipeline}">'
                    + cards
                    + "</div>"
                )
        groups.extend(
            '<div class="relighting-pair">' + figure + "</div>"
            for figure in remaining.values()
        )
        content = '<div class="relighting-groups">' + "".join(groups) + "</div>"
    else:
        grid_class = {
            "square": " render-samples-grid",
            "row": " render-samples-row",
        }.get(layout, "")
        content = (
            f'<div class="render-samples{grid_class}">'
            + "".join(figures.values())
            + "</div>"
        )
    return (
        '<section class="panel image-gallery"><h2>Rendered images</h2>'
        f'<p class="section-note">{note}</p>' + content + "</section>"
    )


def _emissive_transport_panel(
    results: Sequence[Mapping[str, Any]], artifact_root: Path | None
) -> str:
    """Embed the optional untimed native emitter-to-Gaussian receiver control."""
    row = next((row for row in results if row.get("emissive_transport")), None)
    if row is None:
        return ""
    audit = row["emissive_transport"]
    figures = []
    for name, label in (("off", "Mesh emission off"), ("on", "Mesh emission on")):
        control = (audit.get("controls") or {}).get(name) or {}
        captured = _camera_wall_png(
            {"status": "ok", "camera_count": 1, **control},
            artifact_root,
            single_view=True,
        )
        if captured is not None:
            encoded = base64.b64encode(captured[0]).decode("ascii")
            figures.append(
                '<figure class="render-sample"><img loading="lazy" src="data:image/png;base64,'
                + encoded
                + '" alt="'
                + _escape(label)
                + '"><figcaption>'
                + _escape(label)
                + "</figcaption></figure>"
            )
    verdict = (
        "Emissive mesh illumination of the splats was detected."
        if audit.get("verified")
        else "Emissive illumination was not established by this control."
    )
    controls = audit.get("controls") or {}
    before = (controls.get("off") or {}).get("mean_receiver_luminance")
    after = (controls.get("on") or {}).get("mean_receiver_luminance")
    return (
        '<section class="panel"><h2>Emissive mesh → splat verification</h2><p>'
        + _escape(verdict)
        + '</p><p class="section-note">This untimed control freezes the measured mesh poses and disables point lights, Gaussian ambient fill, bloom and the radiance cache. Only mesh emission changes. Native HDR luminance is measured on the grass below the sphere, outside conservative bounds of every mesh prop.</p>'
        + "<p>Receiver pixels: "
        + _escape(audit.get("receiver_pixels"))
        + " · Mean linear receiver luminance: "
        + _number(before, 5)
        + " → "
        + _number(after, 5)
        + '.</p><div class="motion-pair">'
        + "".join(figures)
        + '</div><p class="section-note">Controls use independent renderer processes outside performance timing; benchmark measurements are retained.</p></section>'
    )


def _mesh_motion_panel(
    results: Sequence[Mapping[str, Any]], artifact_root: Path | None
) -> str:
    """Show the captured endpoints and native pose evidence for animated meshes."""
    figures = []
    seen = set()
    for row in sorted(results, key=_engine_rank):
        motion = row.get("mesh_animation") or {}
        engine = _engine_key(row)
        if (
            engine in seen
            or row.get("status") != "ok"
            or not motion.get("motion_verified")
        ):
            continue
        before = _camera_wall_png(
            {
                **row,
                "capture_output": row.get("initial_capture_output"),
                "sample_output": row.get("initial_sample_output"),
            },
            artifact_root,
            single_view=True,
        )
        after = _camera_wall_png(row, artifact_root, single_view=True)
        if before is None or after is None:
            continue
        seen.add(engine)
        pairs = []
        for captured, label, frame, seconds in (
            (
                before,
                "After warmup",
                motion.get("initial_frame"),
                motion.get("initial_time_s"),
            ),
            (
                after,
                "After measurement",
                motion.get("final_frame"),
                motion.get("final_time_s"),
            ),
        ):
            image = base64.b64encode(captured[0]).decode("ascii")
            pairs.append(
                f'<figure class="render-sample"><img loading="lazy" src="data:image/png;base64,{image}" alt="{_escape(_engine_name(row))}: {_escape(label)}"><figcaption>{_escape(label)} · frame {_escape(frame)} · {_number(seconds, 3)} s</figcaption></figure>'
            )
        figures.append(
            '<article class="render-sample"><h3>'
            + _escape(_engine_name(row))
            + '</h3><div class="motion-pair">'
            + "".join(pairs)
            + '</div><p class="section-note">'
            + _escape(motion.get("props_per_scene"))
            + " material props · native rotation verified · maximum pose error "
            + _number(motion.get("maximum_pose_error"), 7)
            + "</p></article>"
        )
    if not figures:
        return ""
    return (
        '<section class="panel"><h2>Rotating mesh evidence</h2><p class="section-note">The configured material props move and rotate on a shared animation clock. Camera and lights stay fixed. Native pose readback verifies both translation and rotation; these are actual captured endpoints.</p><div class="render-samples">'
        + "".join(figures)
        + "</div></section>"
    )


def _status_table(results: Sequence[Mapping[str, Any]]) -> str:
    rows = []
    for r in results:
        if r.get("status") == "ok":
            continue
        message = r.get("reason") or r.get("error_log_tail") or "missing result"
        rows.append(
            f"<li><strong>{_escape(_engine_name(r))} c{r.get('camera_count')}</strong>: {_escape(r.get('status'))} — {_escape(str(message)[-1200:])}</li>"
        )
    return (
        '<section class="panel"><h2>Incomplete cases</h2><ul>'
        + "".join(rows)
        + "</ul></section>"
        if rows
        else ""
    )


def _loaded_data_detail(
    result: Mapping[str, Any], configuration: Mapping[str, Any]
) -> str:
    engine = _engine_key(result)
    compression = result.get("compression") or {}
    if engine == "dexsim-bit-compressed" or result.get("compressed_asset"):
        tier = compression.get("tier")
        label = "Compressed asset" + (f" ({tier} tier)" if tier else "")
        artifact = result.get("compressed_asset") or configuration.get(
            "dexsim_compressed"
        )
    elif engine == "dexsim-hlod" or result.get("lod_sidecar"):
        label = "Original PLY + HLOD"
        artifact = (
            result.get("lod_asset")
            or result.get("lod_sidecar")
            or configuration.get("dexsim_lod")
        )
    else:
        label = "Original PLY"
        artifact = result.get("asset") or configuration.get("ply")
    fingerprint = artifact if isinstance(artifact, Mapping) else {"path": artifact}
    parts = [label]
    if fingerprint.get("path") and engine != "dexsim-hlod":
        parts.append(Path(str(fingerprint["path"])).name)
    if fingerprint.get("sha256"):
        parts.append("SHA256 " + str(fingerprint["sha256"])[:16] + "…")
    return " · ".join(parts)


def _provenance(payload: Mapping[str, Any], source_label: str) -> str:
    configuration = payload.get("configuration") or {}
    results = _participants(payload.get("summary") or payload.get("results") or [])
    valid = _valid_results(results)
    first = valid[0] if valid else {}
    asset = first.get("asset") or {}
    engine_rows = []
    seen = set()
    for result in valid:
        engine = _engine_name(result)
        if engine in seen:
            continue
        seen.add(engine)
        version = result.get("engine_version")
        commit = result.get("engine_commit")
        detail = " · ".join(
            str(value)
            for value in (
                version,
                commit,
                result.get("batch_api"),
                result.get("render_mode"),
                result.get("reconstruction"),
            )
            if value
        )
        detail += " · Loaded data: " + _loaded_data_detail(result, configuration)
        if result.get("comparison") == "relighting":
            detail += " · Shading: " + str(result.get("shading_mode", "—"))
            budget = result.get("path_budgets") or {}
            if budget:
                detail += " · Max bounces: " + str(budget.get("max_bounces", "—"))
                detail += " · SPP: " + str(budget.get("samples_per_pixel", "—"))
            if result.get("isaac_lighting_profile"):
                detail += " · Lighting: " + str(result["isaac_lighting_profile"])
                detail += " · Mesh-light sampling: " + str(
                    result.get("mesh_light_sampling_enabled")
                )
            motion = result.get("mesh_animation") or {}
            if motion.get("motion_verified"):
                detail += (
                    " · Animated mesh props: "
                    + str(motion["props_per_scene"])
                    + " · verified native poses"
                )
            if result.get("output_srgb") is not None:
                detail += " · output_srgb=" + str(result["output_srgb"])
            detail += " · Secondary geometry: " + str(
                result.get("secondary_geometry", "—")
            )
            proxy = result.get("gaussian_proxy") or {}
            if proxy.get("sha256"):
                detail += " · Mesh-proxy SHA256 " + str(proxy["sha256"])
            mdl = result.get("relighting_mdl") or {}
            if mdl.get("sha256"):
                detail += " · MDL SHA256 " + str(mdl["sha256"])
        engine_rows.append(
            f"<li><strong>{_escape(engine)}</strong> {_escape(detail)}</li>"
        )
    resolution = configuration.get("resolution") or first.get("resolution") or []
    resolution_text = "×".join(str(value) for value in resolution) or "—"
    skipped_cells = [
        cell
        for cell in configuration.get("skipped_cells") or []
        if str(cell).partition(":")[0] != "gsplat"
    ]
    skipped_html = (
        "<dt>Skipped cells</dt><dd>"
        + _escape(", ".join(str(value) for value in skipped_cells))
        + "</dd>"
        if skipped_cells
        else ""
    )
    variant_policy = configuration.get("variant_policy")
    if (
        variant_policy
        and "hlod" in str(variant_policy).lower()
        and not any(_engine_key(row) == "dexsim-hlod" for row in results)
    ):
        variant_policy = None
    variant_html = (
        "<dt>Variant policy</dt><dd>" + _escape(variant_policy) + "</dd>"
        if variant_policy
        else ""
    )
    lighting_html = ""
    if configuration.get("comparison") == "relighting":
        rig = configuration.get("relighting_rig") or {}
        lighting_html = (
            "<h3>Shared lighting contract</h3><p>Gaussian indirect lighting: per measured case · IsaacSim profile: "
            + _escape(configuration.get("isaac_lighting_profile", "legacy direct-only"))
            + " · output_srgb="
            + _escape(configuration.get("output_srgb", "not recorded"))
            + ".</p>"
        )
        if configuration.get("light_shadow_policy") == "mesh-and-light-enabled":
            lighting_html += "<p>Shadow controls stay enabled in every case. IsaacSim Gaussian casting is explicitly enabled with doNotCastShadows=False.</p>"
        lighting_html += (
            "<p>Constant SH0-albedo ambient fill: "
            + _escape(configuration.get("gaussian_ambient", "not recorded"))
            + ". This fill is separate from traced indirect lighting.</p>"
        )
        lighting_html += (
            "<p>Rig SHA-256: <code>"
            + _escape(rig.get("sha256", "not measured"))
            + "</code></p>"
        )
        lighting_html += (
            "<pre>"
            + _escape(
                json.dumps(configuration.get("relighting_lights") or [], indent=2)
            )
            + "</pre>"
        )
        lighting_html += (
            "<p>Gaussian asset-to-world pose:</p><pre>"
            + _escape(json.dumps(configuration.get("gaussian_pose"), indent=2))
            + "</pre>"
        )
    return f"""
    <section class="panel provenance">
      <h2>Run contract and provenance</h2>
      <dl>
        <dt>Source JSON</dt><dd><code>{_escape(Path(source_label).name if source_label else 'generated in memory')}</code></dd>
        <dt>Created</dt><dd>{_escape(payload.get('created_at', '—'))}</dd>
        <dt>Asset</dt><dd><code>{_escape(Path(str(asset.get('path') or configuration.get('ply', '—'))).name)}</code></dd>
        <dt>Asset SHA-256</dt><dd><code>{_escape(asset.get('sha256', '—'))}</code></dd>
        <dt>Gaussians</dt><dd>{_escape(first.get('gaussian_count', '—'))}</dd>
        <dt>Per-camera output</dt><dd>{_escape(resolution_text)}</dd>
        {('<dt>Quality illustration output</dt><dd>' + _escape('×'.join(map(str, configuration['quality_resolution']))) + '</dd>') if configuration.get('quality_resolution') else ''}
        <dt>Camera motion</dt><dd>{_escape(configuration.get('camera_motion', '—'))}</dd>
        <dt>Quality reference</dt><dd>{_escape(configuration.get('quality_reference') or configuration.get('reference_engine', 'gsplat'))}</dd>
        <dt>Warmup / measured</dt><dd>{_escape(configuration.get('warmup', '—'))} / {_escape(configuration.get('measure', '—'))} frames</dd>{skipped_html}
        {variant_html}
      </dl>
      <h3>Renderer versions and loaded data</h3>
      <ul>{''.join(engine_rows) or '<li>None recorded</li>'}</ul>
      {lighting_html}
    </section>
    """


_BASE_STYLES = """
    :root { color-scheme: dark; --bg:#0c1018; --panel:#151b27; --line:#283247;
      --text:#edf1f8; --muted:#9ba8ba; --accent:#64d8cb; --danger:#ff6b7a; }
    * { box-sizing:border-box; }
    body { margin:0; background:radial-gradient(circle at top,#172033 0,#0c1018 42%);
      color:var(--text); font:14px/1.5 Inter,ui-sans-serif,system-ui,-apple-system,sans-serif; }
    main { width:min(1500px,calc(100% - 32px)); margin:0 auto; padding:42px 0 58px; }
    header { margin-bottom:24px; } h1 { margin:0 0 7px; font-size:clamp(26px,4vw,44px);
      letter-spacing:-.035em; } h2 { margin:0; font-size:19px; } h3 { margin:22px 0 8px; }
    .eyebrow { color:var(--accent); font-weight:700; letter-spacing:.12em;
      text-transform:uppercase; font-size:12px; } .subtitle { color:var(--muted); margin:0; }
    .summary-grid { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:14px;
      margin-bottom:14px; } .summary-card,.panel { background:rgba(21,27,39,.94);
      border:1px solid var(--line); border-radius:16px; box-shadow:0 18px 45px rgba(0,0,0,.2); }
    .summary-card { padding:18px 20px; } .summary-card span,.summary-card em {
      color:var(--muted); display:block; font-style:normal; } .summary-card strong {
      display:block; font-size:29px; margin:5px 0 0; font-variant-numeric:tabular-nums; }
    .summary-card small { color:var(--muted); font-size:15px; }
    .charts { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:14px;
      margin-bottom:14px; } .panel { padding:20px; margin-bottom:14px; }
    .chart-panel svg { display:block; width:100%; margin-top:10px; overflow:visible; }
    .grid line { stroke:#2b3548; stroke-width:1; } .grid text,.axis-label,.legend {
      fill:var(--muted); font-size:12px; } .axis-title { fill:#c7d0dd; font-size:12px; }
    .series { fill:none; stroke-width:3; stroke-linecap:round; stroke-linejoin:round; }
    .point { stroke:#111722; stroke-width:2; } .legend-line { stroke-width:3; }
    .section-heading { display:flex; justify-content:space-between; align-items:baseline;
      gap:12px; margin-bottom:14px; } .section-note { color:var(--muted); font-size:12px; }
    .table-scroll { overflow:auto; } table { width:100%; border-collapse:collapse;
      font-size:12px; } th,td { padding:6px 8px; border-bottom:1px solid var(--line);
      text-align:right; font-variant-numeric:tabular-nums; } td { white-space:nowrap; }
    th { color:var(--muted); font-size:10px; line-height:1.35; white-space:normal;
      letter-spacing:.025em; text-transform:uppercase; }
    th:first-child,td:first-child { text-align:left; } th:first-child { min-width:170px; }
    .engine-row { --engine-tint:rgba(165,177,197,.1); }
    .engine-dexsim { --engine-tint:rgba(83,197,125,.14); }
    .engine-isaacsim { --engine-tint:rgba(107,169,255,.13); }
    .engine-genesis-nyx { --engine-tint:rgba(169,140,255,.13); }
    .engine-gsplat { --engine-tint:rgba(255,189,105,.12); }
    .engine-ovrtx { --engine-tint:rgba(232,140,255,.12); }
    .engine-row.tinted { background:var(--engine-tint); }
    tbody tr:hover { background:var(--engine-tint); }
    .quality-start { border-left:1px solid var(--line); }
    .engine-dot { width:7px; height:7px; border-radius:50%; display:inline-block; margin-right:6px; }
    .status.pending { color:var(--muted); } .provenance pre { overflow:auto; }
    .motion-pair { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:10px; }
    .status.failed { color:var(--danger); font-weight:700; } .failure-message { color:var(--muted); }
    .empty { color:var(--muted); text-align:center!important; padding:30px!important; }
    .render-samples { display:grid; grid-template-columns:minmax(0,1fr); gap:24px; }
    .render-samples-grid,.relighting-pair { display:grid;
      grid-template-columns:repeat(2,minmax(0,1fr)); gap:24px; }
    .render-samples-row { grid-template-columns:repeat(3,minmax(0,1fr)); }
    .relighting-groups { display:grid; gap:24px; }
    .render-sample { min-width:0; margin:0; } .render-sample h3 { margin:0 0 8px; }
    .render-placeholder { aspect-ratio:16/10; box-sizing:border-box;
      display:grid; place-items:center; }
    .render-sample img { display:block; width:100%; height:auto; border:1px solid var(--line);
      border-radius:8px; background:#000; } .render-sample figcaption { color:var(--muted);
      margin-top:7px; font-size:12px; } .image-missing { color:var(--muted); padding:30px 12px;
      border:1px dashed var(--line); border-radius:8px; text-align:center; }
    .provenance dl { display:grid; grid-template-columns:180px 1fr; gap:8px 16px; }
    .provenance dt { color:var(--muted); } .provenance dd { margin:0; min-width:0;
      overflow-wrap:anywhere; } code { color:#b9e7e1; } footer { color:var(--muted);
      text-align:center; padding-top:10px; }
    @media (max-width:1000px) { .summary-grid,.charts { grid-template-columns:1fr 1fr; } }
    @media (max-width:620px) { main { width:min(100% - 20px,1500px); padding-top:24px; }
      .summary-grid,.charts,.render-samples,.relighting-pair { grid-template-columns:1fr; } .section-heading { align-items:flex-start;
      flex-direction:column; } .provenance dl { grid-template-columns:1fr; gap:2px; }
      .provenance dd { margin-bottom:9px; } }
    @media print { :root { color-scheme:light; } body { background:white; color:#111; }
      main { width:100%; padding:0; } .panel,.summary-card { background:white; color:#111;
      box-shadow:none; break-inside:avoid; } .subtitle,.summary-card span,.summary-card em,
      .section-note,.provenance dt { color:#555; } }
    """

_SHEET_STYLES = """
    .sheet-nav { position:sticky; top:0; z-index:6; display:flex; flex-wrap:wrap;
      gap:10px; padding:10px 0; margin:0 0 20px; background:rgba(12,16,24,.94);
      border-bottom:1px solid var(--line); backdrop-filter:blur(8px); }
    .sheet-nav a { color:var(--text); text-decoration:none; font-weight:700;
      font-size:13px; padding:8px 14px; border:1px solid var(--line);
      border-radius:999px; background:rgba(21,27,39,.9); }
    .sheet-nav a[aria-current="page"] { border-color:var(--accent); color:var(--accent); }
    @media print { .sheet[hidden] { display:block !important; } .sheet-nav { display:none; } }
    .sheet-nav a:hover { border-color:var(--accent); color:var(--accent); }
    .sheet { padding-top:6px; margin-top:30px; border-top:1px solid var(--line); }
    .sheet:first-of-type { border-top:0; margin-top:0; }
    .sheet-header { margin:0 0 20px; }
    .sheet-header .eyebrow { margin-bottom:6px; }
    .sheet-header h1 { font-size:clamp(23px,3vw,34px); margin:0 0 6px; }
    .hlod-panel .summary-grid { margin-bottom:14px; }
    .hlod-panel .speedup { color:var(--accent); font-weight:700; }
    .hlod-panel .note { color:var(--muted); font-size:12px; margin:10px 0 0; }
"""


def _summary_grid(
    results: Sequence[Mapping[str, Any]], configuration: Mapping[str, Any]
) -> str:
    valid = _valid_results(results)
    successful = len(valid)
    pending = sum(result.get("status") == "not measured" for result in results)
    failed = len(results) - successful - pending
    peak_throughput_result = max(
        valid,
        key=lambda result: _metric(result, "views_per_second") or -1.0,
        default=None,
    )
    peak_vram_result = max(
        valid,
        key=lambda result: _top_level_number(result, "sampled_process_peak_mib")
        or -1.0,
        default=None,
    )
    cameras = sorted(
        camera
        for camera in {int(result.get("camera_count", 0)) for result in results}
        if camera > 0
    )
    throughput_value = (
        _metric(peak_throughput_result, "views_per_second")
        if peak_throughput_result
        else None
    )
    vram_value = (
        _top_level_number(peak_vram_result, "sampled_process_peak_mib")
        if peak_vram_result
        else None
    )
    return f"""
    <section class="summary-grid">
      <article class="summary-card"><span>Successful cases</span>
        <strong>{successful}<small> / {len(results)}</small></strong>
        <em>{failed} failed{f' · {pending} not measured' if pending else ''}</em></article>
      <article class="summary-card"><span>Camera scale</span>
        <strong>{_escape(cameras[0] if cameras else '—')}–{_escape(cameras[-1] if cameras else '—')}</strong>
        <em>{_escape(configuration.get('camera_motion', 'unknown'))} trajectory</em></article>
      <article class="summary-card"><span>Peak throughput</span>
        <strong>{_number(throughput_value, 1)}</strong>
        <em>views/s · {_escape(_engine_name(peak_throughput_result or {}))}</em></article>
      <article class="summary-card"><span>Peak process VRAM</span>
        <strong>{_number(vram_value, 0)}</strong>
        <em>MiB · {_escape(_engine_name(peak_vram_result or {}))}</em></article>
    </section>
    """


def _hlod_acceleration_panel(
    results: Sequence[Mapping[str, Any]], configuration: Mapping[str, Any]
) -> str:
    """Summarize DexSim HLOD speedup and quality against flat DexSim."""
    valid = _valid_results(results)
    flat = {
        int(row.get("camera_count", 0)): row
        for row in valid
        if row.get("case_engine") == "dexsim-splatting"
    }
    hlod = {
        int(row.get("camera_count", 0)): row
        for row in valid
        if row.get("case_engine") == "dexsim-hlod"
    }
    if not hlod:
        return ""
    rows: list[str] = []
    best: tuple[float, int, Mapping[str, Any]] | None = None
    for camera_count in sorted(hlod):
        hlod_row = hlod[camera_count]
        flat_row = flat.get(camera_count)
        hlod_fps = _metric(hlod_row, "batch_fps")
        flat_fps = _metric(flat_row, "batch_fps") if flat_row else None
        speedup = (
            hlod_fps / flat_fps
            if hlod_fps is not None and flat_fps not in (None, 0.0)
            else None
        )
        quality = hlod_row.get("quality") or {}
        psnr = quality.get("psnr_db")
        if speedup is not None and (best is None or speedup > best[0]):
            best = (speedup, camera_count, hlod_row)
        rows.append(
            "<tr>"
            f"<td>{camera_count}</td>"
            f"<td>{_number(flat_fps, 1)}</td>"
            f"<td>{_number(hlod_fps, 1)}</td>"
            f'<td><span class="speedup">{_number(speedup, 2, "×")}</span></td>'
            f"<td>{_number(_top_level_number(flat_row or {}, 'sampled_process_peak_mib'), 0)}</td>"
            f"<td>{_number(_top_level_number(hlod_row, 'sampled_process_peak_mib'), 0)}</td>"
            f"<td>{_number(psnr, 2)}</td>"
            f"<td>{_number(quality.get('ssim'), 4)}</td>"
            "</tr>"
        )
    best_fps = _metric(best[2], "batch_fps") if best else None
    best_flat_fps = (
        _metric(flat.get(best[1]), "batch_fps") if best and flat.get(best[1]) else None
    )
    best_hlod = best[2] if best else {}
    reference_engine = canonical_engine(
        str(configuration.get("reference_engine") or "gsplat")
    )
    reference_label = (
        "flat DexSim" if reference_engine == "dexsim-splatting" else "gsplat"
    )
    target = configuration.get("lod_target_px")
    cap = configuration.get("lod_max_gaussians")
    gaussian_count = best_hlod.get("gaussian_count") or hlod[sorted(hlod)[0]].get(
        "gaussian_count"
    )
    target_text = f"{float(target):g}" if isinstance(target, (int, float)) else "—"
    cap_text = _number(cap, 0) if cap not in (None, 0) else "automatic"
    return f"""
    <section class="panel hlod-panel" id="hlod-acceleration">
      <div class="section-heading"><h2>HLOD acceleration</h2>
        <span class="section-note">DexSim HLOD versus flat DexSim, same scene and cameras</span></div>
      <div class="summary-grid">
        <article class="summary-card"><span>Peak speedup</span>
          <strong>{_number(best[0] if best else None, 2, "×")}</strong>
          <em>{_escape(f"{best[1]}-camera batch" if best else "—")}</em></article>
        <article class="summary-card"><span>HLOD batch FPS</span>
          <strong>{_number(best_fps, 1)}</strong>
          <em>flat {_number(best_flat_fps, 1)} FPS</em></article>
        <article class="summary-card"><span>HLOD peak VRAM</span>
          <strong>{_number(_top_level_number(best_hlod, "sampled_process_peak_mib"), 0)}</strong>
          <em>MiB · {_escape(_engine_name(best_hlod))}</em></article>
        <article class="summary-card"><span>Quality vs {_escape(reference_label)}</span>
          <strong>{_number((best_hlod.get("quality") or {}).get("psnr_db"), 2)}</strong>
          <em>dB pooled PSNR</em></article>
      </div>
      <div class="table-scroll"><table>
        <thead><tr><th>Cameras</th><th>Flat FPS</th><th>HLOD FPS</th>
          <th>Speedup</th><th>Flat VRAM MiB</th><th>HLOD VRAM MiB</th>
          <th>PSNR vs {_escape(reference_label)}</th><th>SSIM</th></tr></thead>
        <tbody>{''.join(rows)}</tbody>
      </table></div>
      <p class="note">HLOD input supplied; target px <code>{_escape(target_text)}</code>;
        per-camera cap <code>{_escape(cap_text)}</code>; {_escape(_number(gaussian_count, 0))} source Gaussians.
        Flat DexSim, Genesis and the {_escape(reference_label)} reference load
        <code>scene.sh0.ply</code>; DexSim HLOD uses the supplied hierarchy asset. HLOD quality is
        measured against {_escape(reference_label)}. Ratios are medians
        of synchronized batches and are not a like-for-like algorithm comparison with the other
        renderers.</p>
    </section>
    """


def _relighting_sheets(
    payload: Mapping[str, Any], source_label: str, artifact_root: Path | None
) -> str:
    """Separate relighting quality and efficiency into report sheets."""
    payload = report_payload(payload)
    config = dict(payload.get("configuration") or {})
    visual_note = (
        '<p class="section-note">' + _escape(config["visual_refresh_note"]) + "</p>"
        if config.get("visual_refresh_note")
        else ""
    )
    results = _participants(
        [row for row in payload.get("results", []) if isinstance(row, Mapping)]
    )
    existing = {(_engine_key(row), int(row.get("camera_count", 0))) for row in results}
    skipped = set(config.get("skipped_cells", []))
    engines = config.get("engines") or list(RELIGHTING_ENGINES)
    counts = sorted(set(config.get("cameras") or [1, 4, 16, 32]))
    for engine in engines:
        for count in counts:
            if (engine, count) not in existing and f"{engine}:{count}" not in skipped:
                results.append(
                    {
                        "case_engine": engine,
                        "camera_count": count,
                        "status": "not measured",
                        "reason": "No saved measurement for this case.",
                    }
                )
    single = [row for row in results if int(row.get("camera_count", 0)) == 1]
    image_rows = [
        row
        for row in payload.get("image_results", payload.get("results", []))
        if isinstance(row, Mapping) and int(row.get("camera_count", 0)) == 1
    ]
    gallery = _image_gallery(
        image_rows, artifact_root, "none", True, layout="relighting-pairs"
    )
    gallery = gallery.replace(
        "<h2>Rendered images</h2>",
        "<h2>Render Quality · foliage lights and rotating meshes</h2>",
    )
    if not gallery:
        gallery = '<section class="panel"><h2>Render Quality</h2><p>No single-camera photo has completed yet.</p></section>'
    placement = config.get("light_placement") or {}
    light_note = (
        '<section class="panel"><h2>Camera and lights</h2><p>The same asset, fixed camera, bush-light positions/colors and 60 Hz mesh animation are used for every case. Engine-specific scene intensities and tone mapping are recorded separately. Output uses <code>sRGB='
        + _escape(config.get("output_srgb", "not recorded"))
        + '</code>; DLSS-RR runs with native-resolution DLAA.</p><p class="section-note">'
        + _escape(placement.get("description", "Foliage-light preset"))
        + "</p></section>"
    )
    profile_note = ""
    profiles = config.get("case_profiles") or {}
    if profiles:
        settings_rows = []
        engine_lights = config.get("relighting_lights_by_engine") or {}
        for engine in engines:
            profile = profiles.get(engine)
            if not profile:
                continue
            gs = profile.get("gaussian_settings") or {}
            limit = (
                gs.get("num_secondary_bounce")
                if engine.startswith("dexsim-raytrace")
                else None
            )
            coverage = (
                "unlimited"
                if limit == 0
                else str(limit) if limit is not None else "native"
            )
            owner = "dexsim" if engine.startswith("dexsim-") else "isaacsim"
            powers = (
                "/".join(
                    str(light["intensity"]) for light in engine_lights.get(owner, [])
                )
                or "not recorded"
            )
            settings_rows.append(
                "<tr><td>"
                + _escape(ENGINE_NAMES.get(engine, engine))
                + "</td><td>"
                + _escape(profile["max_bounces"])
                + "</td><td>"
                + _escape(coverage)
                + "</td><td>"
                + _escape(powers)
                + "</td><td>"
                + _escape(
                    (profile.get("tone_mapping") or {}).get("operator", "not recorded")
                )
                + "</td></tr>"
            )
        profile_note = (
            '<section class="panel"><h2>Render settings by case</h2><div class="table-scroll"><table>'
            "<thead><tr><th>Case</th><th>Path bounces</th><th>GS secondary hit limit</th>"
            "<th>Point intensities</th><th>Tone mapper</th></tr></thead><tbody>"
            + "".join(settings_rows)
            + '</tbody></table></div><p class="section-note">Raytrace-quality uses the approved 16-bounce, unlimited-Gaussian-coverage preset with indirect lighting, no GI opacity cutoff and split glass paths. Standard cases keep their recorded path budgets. Scene-intensity inputs are not a calibrated cross-engine radiometric match.</p></section>'
        )
    if config.get("run_kind") == "smoke":
        light_note += (
            '<p class="section-note"><strong>Smoke workload:</strong> '
            + _escape(config.get("warmup"))
            + " warmup / "
            + _escape(config.get("measure"))
            + " measured frames; one process per configuration. These timings are not a full performance qualification.</p>"
        )
    nav = '<nav class="sheet-nav"><a href="#sheet-quality">Render Quality</a><a href="#sheet-efficiency">Render Efficiency</a><a href="#sheet-batch-efficiency">Batch Rendering Efficiency</a></nav>'
    quality = (
        '<section class="sheet" id="sheet-quality"><header class="sheet-header"><h1>Render Quality</h1><p class="subtitle">Shared camera and bush-light positions · rotating material props · sRGB='
        + _escape(config.get("output_srgb", "not recorded"))
        + "</p></header>"
        + visual_note
        + light_note
        + profile_note
        + gallery
        + _emissive_transport_panel(image_rows, artifact_root)
        + _mesh_motion_panel(image_rows, artifact_root)
        + "</section>"
    )
    if config.get("capture_only"):
        return (
            '<nav class="sheet-nav"><a href="#sheet-quality">Render Quality</a>'
            "</nav>" + quality
        )
    single_config = {
        **config,
        "cameras": [1],
        "skipped_cells": [cell for cell in skipped if cell.endswith(":1")],
    }
    efficiency = (
        '<section class="sheet" id="sheet-efficiency"><header class="sheet-header"><h1>Render Efficiency · Single Camera</h1><p class="subtitle">Hybrid-Raytracing and Raytrace with/without indirect lighting; Raytrace indirect on uses the quality preset · IsaacSim native lighting · '
        + _escape(config.get("isaac_lighting_profile", "legacy direct-only"))
        + "</p></header>"
        + profile_note
        + _summary_grid(single, single_config)
        + '<div class="charts">'
        + _svg_chart(
            single,
            lambda row: _metric(row, "mean_ms"),
            "Single-camera latency",
            "Mean ms",
        )
        + _svg_chart(
            single,
            lambda row: _top_level_number(row, "sampled_process_peak_mib"),
            "Single-camera peak VRAM",
            "MiB",
        )
        + "</div>"
        + _efficiency_table(single, single_config)
        + _status_table(single)
        + "</section>"
    )
    batch = (
        '<section class="sheet" id="sheet-batch-efficiency"><header class="sheet-header"><h1>Batch Rendering Efficiency</h1><p class="subtitle">Independent camera-count comparison; one-camera rows are the scaling baseline</p></header><p class="section-note">The recorded view is repeated across independent camera slots. Capacity skips and unsupported or failed cases remain visible. IsaacSim uses its native batch API; no substitute renderer is used.</p>'
        + visual_note
        + profile_note
        + '<div class="charts">'
        + _svg_chart(
            results,
            lambda row: _metric(row, "views_per_second"),
            "Batch throughput",
            "Views / second",
        )
        + _svg_chart(
            results,
            lambda row: _metric(row, "mean_ms"),
            "Batch latency",
            "Mean batch ms",
        )
        + "</div>"
        + _efficiency_table(results, config)
        + _status_table(results)
        + _provenance({**payload, "summary": results}, source_label)
        + "</section>"
    )
    if config.get("single_camera_efficiency_sheet") is False:
        nav = nav.replace('<a href="#sheet-efficiency">Render Efficiency</a>', "")
        efficiency = ""
    return nav + quality + efficiency + batch


def _sheet_body(
    payload: Mapping[str, Any],
    source_label: str,
    artifact_root: Path | None,
    *,
    include_lod: bool = True,
    exclude_engines: Sequence[str] = (),
    preview_captures: Mapping[str, Path] | None = None,
) -> str:
    """Render separate relighting sheets, or an existing captured-SH sheet."""
    if (payload.get("configuration") or {}).get("comparison") == "relighting":
        return _relighting_sheets(payload, source_label, artifact_root)
    payload = report_payload(payload)
    excluded = set(exclude_engines)
    included = lambda row: isinstance(row, Mapping) and _engine_key(row) not in excluded
    results = _participants(
        [row for row in payload.get("results", []) if included(row)]
    )
    images = [
        row
        for row in payload.get("image_results", payload.get("results", []))
        if included(row)
    ]
    images.extend(row for row in payload.get("reference_results", []) if included(row))
    config = dict(payload.get("configuration") or {})
    config["skipped_cells"] = [
        cell
        for cell in config.get("skipped_cells", [])
        if cell.partition(":")[0] not in excluded
    ]
    previews = {
        canonical_engine(engine): path
        for engine, path in (preview_captures or {}).items()
    }
    single_samples = ""
    if config.get("cameras") != [1] or "quality_camera_index" in config:
        single_samples = _image_gallery(
            images,
            artifact_root,
            config.get("reference_engine", "gsplat"),
            True,
            camera_index=int(config.get("quality_camera_index", 0)),
            layout=(
                "square"
                if any(_engine_key(row) == "dexsim-hlod" for row in images)
                else "row"
            ),
        ).replace(
            "<h2>Rendered images</h2>",
            "<h2>Render Quality · selected camera</h2>",
        )
    sections = [
        '<section class="panel"><h2>Splatting comparison · captured SH</h2><p>Matched captured-RGB reference, with the uniform output gate disabled.</p></section>',
        (
            (
                '<section class="panel"><p class="section-note">'
                + _escape(config["archive_notice"])
                + "</p></section>"
            )
            if config.get("archive_notice")
            else ""
        ),
        _summary_grid(results, config),
        '<div class="charts">'
        + _svg_chart(
            results,
            lambda row: _metric(row, "views_per_second"),
            "Aggregate throughput",
            "Views / second",
        )
        + _svg_chart(
            results,
            lambda row: _top_level_number(row, "process_memory_after_warmup_mib"),
            "GPU process residency",
            "MiB after warmup",
        )
        + "</div>",
        _efficiency_table(results, config),
        single_samples,
        _image_gallery(
            images,
            artifact_root,
            config.get("reference_engine", "gsplat"),
            config.get("cameras") == [1],
            preview_captures=previews,
        ),
        _status_table(results),
        _sample_table(results),
        _provenance({**payload, "summary": results}, source_label),
    ]
    return "\n".join(section for section in sections if section)


_SHEET_INTERACTION = """<script>
(() => {
  const sheets = [...document.querySelectorAll('main > section.sheet')];
  if (sheets.length < 2) return;
  const ids = new Set(sheets.map(sheet => sheet.id));
  function selectSheet() {
    const requested = location.hash.slice(1);
    const selected = ids.has(requested) ? requested : sheets[0].id;
    sheets.forEach(sheet => { sheet.hidden = sheet.id !== selected; });
    document.querySelectorAll('.sheet-nav a').forEach(link => {
      if (link.hash === '#' + selected) link.setAttribute('aria-current', 'page');
      else link.removeAttribute('aria-current');
    });
  }
  addEventListener('hashchange', selectSheet);
  selectSheet();
})();
</script>"""


def generate_html_document(
    payload: Mapping[str, Any],
    source_label: str = "",
    *,
    artifact_root: Path | None = None,
) -> str:
    """Return a self-contained HTML report for one comparison JSON payload."""
    configuration = payload.get("configuration") or {}
    title = configuration.get("report_title") or (
        "DexSim 3DGS relighting benchmark"
        if configuration.get("comparison") == "relighting"
        else "DexSim 3DGS splatting benchmark"
    )
    generated = datetime.now().astimezone().isoformat(timespec="seconds")
    body = _sheet_body(payload, source_label, artifact_root)
    if configuration.get("comparison", "splatting") == "splatting":
        body = '<section class="sheet" id="sheet-splatting">' + body + "</section>"
    return "\n".join(line.rstrip() for line in f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>{_escape(title)}</title>
  <style>{_BASE_STYLES}{_SHEET_STYLES}</style>
</head>
<body><main>
  <header><div class="eyebrow">Rendering efficiency and quality</div>
    <h1>{_escape(title)}</h1>
    <p class="subtitle">Generated {_escape(generated)} · {_escape(configuration.get('camera_motion', 'unknown'))} cameras · no external assets required</p>
  </header>
  {body}
  <footer>Generated by the DexSim cross-renderer 3DGS benchmark</footer>
</main>{_SHEET_INTERACTION}</body></html>""".splitlines()) + "\n"


def generate_suite_document(
    splatting_sheets: Sequence[Mapping[str, Any]],
    *,
    title: str = "DexVerse 3DGS benchmark",
    relighting_payload: Mapping[str, Any] | None = None,
    relighting_label: str = "",
    relighting_root: Path | None = None,
) -> str:
    """Embed all supplied asset results and samples before the relighting tabs.

    Args:
        splatting_sheets: Ordered records with key, title, payload, source label
            and artifact root; optional preview captures remain untimed evidence.
        title: Document title.
        relighting_payload: Combined batch/HD relighting report, when available.
        relighting_label: Relighting source identifier.
        relighting_root: Directory resolving its capture paths.

    Returns:
        A portable document with independent asset cohorts and embedded images.
    """
    if not splatting_sheets:
        if relighting_payload is None:
            raise ValueError("provide a splatting or relighting report")
        return generate_html_document(
            relighting_payload,
            source_label=relighting_label,
            artifact_root=relighting_root,
        )
    generated = datetime.now().astimezone().isoformat(timespec="seconds")
    keys = set()
    links, bodies = [], []
    for sheet in splatting_sheets:
        key = str(sheet["key"])
        if (
            not key
            or not all(char.isalnum() or char in "-_" for char in key)
            or key in keys
            or key in ("quality", "efficiency", "batch-efficiency")
        ):
            raise ValueError(f"invalid or duplicate splatting sheet key: {key}")
        keys.add(key)
        payload = sheet["payload"]
        if (payload.get("configuration") or {}).get(
            "comparison", "splatting"
        ) != "splatting":
            raise ValueError(f"{key} must contain splatting results")
        heading = str(sheet.get("title") or key)
        config = payload.get("configuration") or {}
        if key.lower() == "library" or Path(
            str(config.get("ply") or "")
        ).name.startswith("elegant_library_with_fireplace_2m"):
            raise ValueError("Library asset is excluded pending license clarification")
        results = _participants(
            [
                row
                for row in report_payload(payload).get("results", [])
                if isinstance(row, Mapping)
            ]
        )
        body = ""
        if sheet.get("include_lod", True):
            body += _hlod_acceleration_panel(results, config)
        body += _sheet_body(
            payload,
            str(sheet.get("source_label", "")),
            sheet.get("artifact_root"),
            include_lod=sheet.get("include_lod", True),
            preview_captures=sheet.get("preview_captures"),
        )
        asset = Path(str(config.get("ply") or "")).name or "not recorded"
        links.append(f'<a href="#sheet-{_escape(key)}">{_escape(heading)}</a>')
        bodies.append(
            f'<section class="sheet" id="sheet-{_escape(key)}">'
            '<header class="sheet-header"><div class="eyebrow">Splatting</div>'
            f'<h1>{_escape(heading)}</h1><p class="subtitle">'
            f'asset <code>{_escape(asset)}</code> · source {_escape(Path(str(sheet.get("source_label", ""))).name)}'
            "</p></header>" + body + "</section>"
        )
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_escape(title)}</title><style>{_BASE_STYLES}{_SHEET_STYLES}</style></head>
<body><main><header><div class="eyebrow">3DGS rendering comparison</div>
<h1>{_escape(title)}</h1><p class="subtitle">Splatting asset cohorts and relighting
quality/efficiency remain separate · generated {_escape(generated)} · images and
charts embedded; no external runtime dependencies</p></header>
<nav class="sheet-nav">{"".join(links)}</nav>{"".join(bodies)}
  <footer>Generated by the DexSim cross-renderer 3DGS benchmark</footer>
</main>{_SHEET_INTERACTION}</body></html>
"""
    return append_relighting_sheet(
        document,
        relighting_payload,
        source_label=relighting_label,
        artifact_root=relighting_root,
    )


def generate_two_sheet_document(
    dexshop_payload: Mapping[str, Any],
    hlod_payload: Mapping[str, Any],
    *,
    dexshop_label: str = "",
    hlod_label: str = "",
    dexshop_root: Path | None = None,
    hlod_root: Path | None = None,
    hlod_preview_captures: Mapping[str, Path] | None = None,
    title: str = "DexSim 3DGS benchmark",
    relighting_payload: Mapping[str, Any] | None = None,
    relighting_label: str = "",
    relighting_root: Path | None = None,
) -> str:
    """Render the DexShop3 sheet first and the Opole HLOD sheet after it."""
    generated = datetime.now().astimezone().isoformat(timespec="seconds")
    dexshop_config = dexshop_payload.get("configuration") or {}
    hlod_config = hlod_payload.get("configuration") or {}
    dexshop_body = _sheet_body(
        dexshop_payload,
        dexshop_label,
        dexshop_root,
        include_lod=False,
        exclude_engines=("dexsim-hlod", "dexsim-bit-compressed"),
    )
    hlod_results = _participants(
        [
            row
            for row in report_payload(hlod_payload).get("results", [])
            if isinstance(row, Mapping)
        ]
    )
    hlod_body = _hlod_acceleration_panel(hlod_results, hlod_config) + _sheet_body(
        hlod_payload,
        hlod_label,
        hlod_root,
        include_lod=True,
        preview_captures=hlod_preview_captures,
    )
    dexshop_asset = Path(str(dexshop_config.get("ply") or "")).name or "—"
    hlod_asset = Path(str(hlod_config.get("ply") or "")).name or "—"
    hlod_sidecar = Path(str(hlod_config.get("dexsim_lod") or "")).name or "—"
    navigation = (
        '<nav class="sheet-nav">'
        '<a href="#sheet-dexshop3">Sheet 1 · DexShop3</a>'
        '<a href="#sheet-hlod">Sheet 2 · University HLOD</a>'
        "</nav>"
    )
    sheet1 = f"""
    <section class="sheet" id="sheet-dexshop3">
      <header class="sheet-header">
        <div class="eyebrow">Sheet 1 · DexShop3</div>
        <h1>DexShop3 — splatting: DexSim vs Genesis</h1>
        <p class="subtitle">asset <code>{_escape(dexshop_asset)}</code> · HLOD results follow on Sheet 2 · generated {_escape(generated)}</p>
      </header>
      {dexshop_body}
    </section>
    """
    sheet2 = f"""
    <section class="sheet" id="sheet-hlod">
      <header class="sheet-header">
        <div class="eyebrow">Sheet 2 · University of Opole</div>
        <h1>University of Opole — HLOD acceleration</h1>
        <p class="subtitle">flat asset <code>{_escape(hlod_asset)}</code> · HLOD sidecar <code>{_escape(hlod_sidecar)}</code> · flat reference and competitor renderers load the flat PLY · generated {_escape(generated)}</p>
      </header>
      {hlod_body}
    </section>
    """
    document = "\n".join(line.rstrip() for line in f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>{_escape(title)}</title>
  <style>{_BASE_STYLES}{_SHEET_STYLES}</style>
</head>
<body><main>
  <header><div class="eyebrow">Cross-renderer 3DGS benchmark</div>
    <h1>{_escape(title)}</h1>
    <p class="subtitle">Splatting: DexShop3 and University of Opole HLOD · Relighting: standard and quality presets, separate visual and batch efficiency · generated {_escape(generated)} · no external assets required</p>
  </header>
  {navigation}
  {sheet1}
  {sheet2}
  <footer>Generated by the DexSim cross-renderer 3DGS benchmark</footer>
</main>{_SHEET_INTERACTION}</body></html>""".splitlines()) + "\n"
    return append_relighting_sheet(
        document,
        relighting_payload,
        source_label=relighting_label,
        artifact_root=relighting_root,
    )


def append_relighting_sheet(
    document: str,
    payload: Mapping[str, Any] | None = None,
    *,
    source_label: str = "",
    artifact_root: Path | None = None,
) -> str:
    """Append a relighting sheet, explicitly showing missing measurements.

    Args:
        document: Existing standalone benchmark HTML.
        payload: Saved direct-relighting results, or None before measurement.
        source_label: Source JSON label displayed in provenance.
        artifact_root: Directory used to resolve saved capture paths.

    Returns:
        HTML containing the separate direct-relighting sheet.
    """
    if payload is None:
        payload = {
            "configuration": {
                "comparison": "relighting",
                "engines": list(RELIGHTING_ENGINES),
                "cameras": [1, 4, 16, 32],
                "output_srgb": True,
                "dexsim_output_srgb": True,
                "dexsim_rt_mode": "dlss-rr",
                "isaac_lighting_profile": "full-effects",
            },
            "results": [],
        }
    if (payload.get("configuration") or {}).get("comparison") != "relighting":
        raise ValueError("--relighting-json must contain a relighting comparison")
    body = _relighting_sheets(payload, source_label, artifact_root)
    if "</nav>" in document:
        nav_end = body.find("</nav>") + len("</nav>")
        links = body[body.find(">") + 1 : body.find("</nav>")]
        document = document.replace("</nav>", links + "</nav>", 1)
        body = body[nav_end:]
    elif 'id="sheet-splatting"' in document:
        nav_end = body.find("</nav>") + len("</nav>")
        links = body[body.find(">") + 1 : body.find("</nav>")]
        navigation = (
            '<nav class="sheet-nav"><a href="#sheet-splatting">Splatting</a>'
            + links
            + "</nav>"
        )
        document = document.replace(
            '<section class="sheet" id="sheet-splatting">',
            navigation + '<section class="sheet" id="sheet-splatting">',
            1,
        )
        body = body[nav_end:]
    return document.replace("  <footer>", body + "\n  <footer>", 1)


def write_html_report(input_path: Path, output_path: Path | None = None) -> Path:
    """Load one comparison JSON file and write its sibling HTML report."""
    input_path = input_path.resolve()
    with input_path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, Mapping):
        raise ValueError("comparison JSON root must be an object")
    destination = (
        output_path.resolve()
        if output_path is not None
        else input_path.with_suffix(".html")
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        generate_html_document(
            {
                **payload,
                "image_results": payload.get(
                    "image_results", payload.get("results", [])
                ),
                "results": payload.get("summary") or payload.get("results", []),
            },
            source_label=input_path.name,
            artifact_root=input_path.parent,
        ),
        encoding="utf-8",
    )
    return destination


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="comparison JSON result")
    parser.add_argument("--output", type=Path, help="output HTML path")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    destination = write_html_report(args.input, args.output)
    print(f"Wrote {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
