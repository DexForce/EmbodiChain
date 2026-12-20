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

"""Showcase DexSim 0.7.0 3D Gaussian Splatting capabilities through EmbodiChain.

Run from the repository root with DexSim 0.7.0+::

    python examples/sim/gaussian_rendering_showcase.py
    python examples/sim/gaussian_rendering_showcase.py --output outputs/gaussian_showcase

This example generates dense procedural 3DGS assets with exact authored surface
normals (no external downloads required) and renders four isolated showcases:

1. **Rendering Approaches & Relighting**: compares ``splatting`` (``captured_sh``),
   ``hybrid_ray_tracing`` (``captured_sh`` and ``approximate_lambert`` + GI), and
   ``ray_tracing`` (``approximate_lambert`` + GI) with mirror reflections and
   dynamic colored shadows.
2. **Geometry Outputs & Depth Opacity Threshold**: renders ``color``, world-space
   ``normal``, Entity ID ``mask`` (mapped via ``get_render_ids()``), and compares
   ``depth_opacity_threshold`` (``0.10`` vs ``0.50``) through a translucent
   foreground Gaussian veil.
3. **Per-Camera Splat Sorting**: switches live between ``depth`` (view-Z) and
   ``radial`` (Euclidean) sorting via ``Camera.set_gaussian_sort_mode()`` on
   off-axis overlapping Gaussians.
4. **Differentiable CUDA Capture & Fitting**: binds a Gaussian ``VisualObject``
   through ``SimulationManager.bind_gaussian_capture()`` and jointly fits 6-DoF
   SE(3) pose and RGB color gain using PyTorch autograd.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

os.environ.setdefault("EMBODICHAIN_SIM_EXIT_PROCESS", "0")

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation
import torch

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    DenoisingCfg,
    GaussianRenderCfg,
    GaussianSplatCfg,
    LightCfg,
    RenderCfg,
    RigidObjectCfg,
    UsdImportCfg,
    UsdSourceCfg,
    VisualObjectCfg,
)
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.sim.sensors import CameraCfg
from embodichain.lab.sim.shapes import CubeCfg
from embodichain.lab.visualization.cfg import VisualizationCfg

__all__ = ["main"]

_SH_C0 = 0.28209479177387814


# ---------------------------------------------------------------------------
# Procedural 3DGS PLY / USD asset builders (with exact outward unit normals)
# ---------------------------------------------------------------------------


def _rot_from_normal(normal: np.ndarray) -> np.ndarray:
    """Build a right-handed (w, x, y, z) quaternion aligning +Z with ``normal``."""
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    t1 = np.cross(ref, n)
    t1 /= max(float(np.linalg.norm(t1)), 1e-12)
    t2 = np.cross(n, t1)
    mat = np.column_stack((t1, t2, n))
    xyzw = Rotation.from_matrix(mat).as_quat()
    return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float32)


def _write_ply(path: Path, rows: list[tuple[float, ...]]) -> None:
    """Write a standard 3DGS ASCII PLY with authored surface normals."""
    fields = (
        "x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 "
        "rot_0 rot_1 rot_2 rot_3 nx ny nz"
    ).split()
    header = (
        f"ply\nformat ascii 1.0\nelement vertex {len(rows)}\n"
        + "".join(f"property float {name}\n" for name in fields)
        + "end_header\n"
    )
    lines = [" ".join(f"{v:.6f}" for v in row) for row in rows]
    path.write_text(header + "\n".join(lines) + "\n")


def _logit(alpha: float) -> float:
    alpha = min(max(alpha, 1e-4), 1.0 - 1e-4)
    return math.log(alpha / (1.0 - alpha))


def _dc(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    return tuple((c - 0.5) / _SH_C0 for c in rgb)


def _build_sculpture_ply(path: Path) -> None:
    """Build a smooth coral-gold sphere + tilted teal torus + cobalt cap accents."""
    rows: list[tuple[float, ...]] = []

    # 1. Core Fibonacci sphere (radius 0.24 m)
    n_sphere = 1800
    r_sphere = 0.24
    golden = math.pi * (3.0 - math.sqrt(5.0))
    s_tan = math.log(0.022)
    s_nrm = math.log(0.006)
    op = _logit(0.96)
    for i in range(n_sphere):
        z = 1.0 - 2.0 * (i + 0.5) / n_sphere
        rad = math.sqrt(max(0.0, 1.0 - z * z))
        theta = golden * i
        n = np.array(
            [rad * math.cos(theta), rad * math.sin(theta), z], dtype=np.float64
        )
        pos = r_sphere * n
        # Subtle latitude color gradient from terracotta to warm gold.
        t = 0.5 * (z + 1.0)
        rgb = (0.90 - 0.08 * t, 0.36 + 0.42 * t, 0.22 + 0.14 * t)
        q = _rot_from_normal(n)
        rows.append((*pos, *_dc(rgb), op, s_tan, s_tan, s_nrm, *q, *n))

    # 2. Tilted equatorial torus ring (major R=0.33 m, minor r=0.055 m)
    tilt = Rotation.from_euler("xy", [24.0, -18.0], degrees=True).as_matrix()
    r_major, r_minor = 0.33, 0.055
    s_tor_tan = math.log(0.017)
    s_tor_nrm = math.log(0.005)
    for i_u in range(64):
        u = 2.0 * math.pi * i_u / 64.0
        cu, su = math.cos(u), math.sin(u)
        for i_v in range(18):
            v = 2.0 * math.pi * i_v / 18.0
            cv, sv = math.cos(v), math.sin(v)
            p_loc = np.array(
                [
                    (r_major + r_minor * cv) * cu,
                    (r_major + r_minor * cv) * su,
                    r_minor * sv,
                ]
            )
            n_loc = np.array([cv * cu, cv * su, sv])
            pos = tilt @ p_loc
            n = tilt @ n_loc
            n /= max(float(np.linalg.norm(n)), 1e-12)
            # Teal-to-mint banding around the ring to make rotation unmistakable.
            band = 0.5 + 0.5 * math.cos(2.0 * u)
            rgb = (0.12 + 0.10 * band, 0.68 + 0.18 * band, 0.78 + 0.14 * band)
            q = _rot_from_normal(n)
            rows.append((*pos, *_dc(rgb), op, s_tor_tan, s_tor_tan, s_tor_nrm, *q, *n))

    # 3. Asymmetric cobalt-blue satellite orb on top-right for unmistakable 6-DoF orientation
    sat_center = np.array([0.19, -0.11, 0.21])
    sat_radius = 0.075
    s_sat = math.log(0.014)
    for i in range(280):
        z = 1.0 - 2.0 * (i + 0.5) / 280
        rad = math.sqrt(max(0.0, 1.0 - z * z))
        theta = golden * i
        n = np.array(
            [rad * math.cos(theta), rad * math.sin(theta), z], dtype=np.float64
        )
        pos = sat_center + sat_radius * n
        rgb = (0.20, 0.42, 0.94)
        q = _rot_from_normal(n)
        rows.append((*pos, *_dc(rgb), op, s_sat, s_sat, math.log(0.004), *q, *n))

    _write_ply(path, rows)


def _build_translucent_veil_ply(path: Path) -> None:
    """Build a translucent cyan Gaussian veil (cumulative opacity ~0.34)."""
    rows: list[tuple[float, ...]] = []
    n = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    q = _rot_from_normal(n)
    # Non-overlapping grid of translucent discs so pixel opacity stays ~0.32 (between 0.10 and 0.50).
    xs = np.linspace(-0.34, 0.34, 15)
    zs = np.linspace(-0.26, 0.26, 12)
    s_xy = math.log(0.020)
    s_z = math.log(0.004)
    op = _logit(0.32)
    rgb = (0.18, 0.85, 0.95)
    for x in xs:
        for z in zs:
            rows.append(
                (float(x), 0.0, float(z), *_dc(rgb), op, s_xy, s_xy, s_z, *q, *n)
            )
    _write_ply(path, rows)


def _build_usd_orb_asset(directory: Path) -> Path:
    """Author a USD RigidBody referencing a compact emerald 3DGS PLY."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    ply_path = directory / "emerald_orb.ply"
    rows: list[tuple[float, ...]] = []
    n_pts = 480
    r = 0.13
    golden = math.pi * (3.0 - math.sqrt(5.0))
    s_tan, s_nrm, op = math.log(0.017), math.log(0.005), _logit(0.96)
    for i in range(n_pts):
        z = 1.0 - 2.0 * (i + 0.5) / n_pts
        rad = math.sqrt(max(0.0, 1.0 - z * z))
        theta = golden * i
        n = np.array(
            [rad * math.cos(theta), rad * math.sin(theta), z], dtype=np.float64
        )
        pos = r * n
        rgb = (0.18, 0.82, 0.44)
        q = _rot_from_normal(n)
        rows.append((*pos, *_dc(rgb), op, s_tan, s_tan, s_nrm, *q, *n))
    _write_ply(ply_path, rows)

    usd_path = directory / "emerald_orb.usda"
    stage = Usd.Stage.CreateNew(str(usd_path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")
    body = UsdGeom.Xform.Define(stage, "/EmeraldOrb").GetPrim()
    stage.SetDefaultPrim(body)
    UsdGeom.Xformable(body).AddTranslateOp().Set(Gf.Vec3d(0.0, -0.35, 0.18))
    UsdPhysics.RigidBodyAPI.Apply(body)
    UsdPhysics.MassAPI.Apply(body).CreateMassAttr(0.4)
    visual = UsdGeom.Xform.Define(stage, "/EmeraldOrb/Visual").GetPrim()
    visual.GetReferences().AddReference("./emerald_orb.ply")
    collider = UsdGeom.Sphere.Define(stage, "/EmeraldOrb/Collision")
    collider.CreateRadiusAttr(0.13)
    collider.CreateVisibilityAttr("invisible")
    UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
    stage.GetRootLayer().Save()
    return usd_path


def _build_sort_pair_ply(path: Path) -> None:
    """Build off-axis overlapping Gaussian discs where view-Z and radial orders invert.

    For camera at (0, -1.5, 0.7) looking along +Y:
    - Inner orange splat at (x=+/-0.84, y=0.05): view_z=1.55, radial=1.763
    - Outer cyan splat at (x=+/-1.20, y=-0.03): view_z=1.47, radial=1.898
    Under Depth sort, 1.47 < 1.55 -> Cyan renders in front of Orange.
    Under Radial sort, 1.763 < 1.898 -> Orange renders in front of Cyan.
    """
    rows: list[tuple[float, ...]] = []
    n = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    q = _rot_from_normal(n)
    op = _logit(0.95)
    s_big = math.log(0.27)
    s_thin = math.log(0.03)
    orange = (1.0, 0.38, 0.06)
    cyan = (0.04, 0.86, 1.0)
    gold = (0.98, 0.82, 0.18)

    for sign in (-1.0, 1.0):
        # Inner splat (larger view-Z, smaller radial distance)
        rows.append(
            (sign * 0.86, 0.05, 0.70, *_dc(orange), op, s_big, s_big, s_thin, *q, *n)
        )
        # Outer splat (smaller view-Z, larger radial distance)
        rows.append(
            (sign * 1.14, -0.03, 0.70, *_dc(cyan), op, s_big, s_big, s_thin, *q, *n)
        )

    # Center reference splat pair (on-axis: depth and radial order agree).
    rows.append(
        (
            0.0,
            0.15,
            0.70,
            *_dc(gold),
            _logit(0.92),
            math.log(0.16),
            math.log(0.16),
            s_thin,
            *q,
            *n,
        )
    )
    rows.append(
        (
            0.0,
            -0.05,
            0.70,
            *_dc((0.58, 0.32, 0.92)),
            _logit(0.65),
            math.log(0.11),
            math.log(0.11),
            s_thin,
            *q,
            *n,
        )
    )
    _write_ply(path, rows)


# ---------------------------------------------------------------------------
# Visualization & annotation helpers (pure Pillow + NumPy)
# ---------------------------------------------------------------------------


def _load_font(size: int, *, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for candidate in candidates:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def _colorize_turbo(
    values: np.ndarray, vmin: float, vmax: float, invalid_mask: np.ndarray | None = None
) -> np.ndarray:
    """Map scalar values to an RGB colormap without requiring matplotlib."""
    t = np.clip((values - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    # Smooth perceptually legible palette (deep navy -> teal -> yellow -> crimson)
    stops = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
    colors = np.array(
        [
            [24, 34, 96],
            [22, 150, 178],
            [128, 212, 102],
            [248, 186, 52],
            [216, 48, 42],
        ],
        dtype=np.float32,
    )
    out = np.zeros((*t.shape, 3), dtype=np.uint8)
    for c in range(3):
        out[..., c] = np.interp(t, stops, colors[:, c]).astype(np.uint8)
    if invalid_mask is not None:
        out[invalid_mask] = (20, 24, 32)
    return out


def _colorize_normals(normals: np.ndarray) -> np.ndarray:
    """Convert unit world-space normals [-1, 1] to RGB visualization."""
    norm = np.linalg.norm(normals, axis=-1, keepdims=True)
    valid = norm[..., 0] > 1e-3
    unit = np.where(norm > 1e-6, normals / np.maximum(norm, 1e-6), 0.0)
    rgb = np.clip((unit * 0.5 + 0.5) * 255.0, 0.0, 255.0).astype(np.uint8)
    rgb[~valid] = (20, 24, 32)
    return rgb


def _colorize_mask(
    mask: np.ndarray, id_groups: list[tuple[str, list[int], tuple[int, int, int]]]
) -> np.ndarray:
    """Color-code Entity ID mask pixels by EmbodiChain logical asset."""
    h, w = mask.shape
    out = np.full((h, w, 3), (20, 24, 32), dtype=np.uint8)
    u32 = mask.astype(np.int64) & 0xFFFFFFFF
    assigned = np.zeros((h, w), dtype=bool)
    for _, ids, color in id_groups:
        hit = np.isin(u32, [int(i) & 0xFFFFFFFF for i in ids])
        out[hit] = color
        assigned |= hit
    other = (u32 != 0) & (~assigned)
    out[other] = (115, 125, 145)
    return out


def _label_tile(
    rgb: np.ndarray, title: str, subtitle: str = "", *, badge: str = ""
) -> Image.Image:
    """Wrap an RGB numpy array in a cleanly titled card."""
    tile = Image.fromarray(rgb.astype(np.uint8))
    w, h = tile.size
    header_h = 54 if subtitle else 34
    card = Image.new("RGB", (w, h + header_h), (22, 27, 34))
    card.paste(tile, (0, header_h))
    draw = ImageDraw.Draw(card)
    font_title = _load_font(15, bold=True)
    font_sub = _load_font(11, bold=False)
    badge_w = 0
    if badge:
        font_badge = _load_font(11, bold=True)
        bbox = draw.textbbox((0, 0), badge, font=font_badge)
        bw, bh = bbox[2] - bbox[0] + 14, bbox[3] - bbox[1] + 8
        bx, by = w - bw - 8, 6
        badge_w = bw + 16
        draw.rounded_rectangle([bx, by, bx + bw, by + bh], radius=5, fill=(35, 134, 54))
        draw.text((bx + 7, by + 3), badge, fill=(255, 255, 255), font=font_badge)
    # Shrink title font slightly if needed so it never touches the badge.
    max_title_w = max(w - badge_w - 16, 80)
    for sz in (15, 14, 13, 12):
        font_title = _load_font(sz, bold=True)
        tb = draw.textbbox((0, 0), title, font=font_title)
        if tb[2] - tb[0] <= max_title_w:
            break
    draw.text((10, 7), title, fill=(242, 246, 252), font=font_title)
    if subtitle:
        for sz in (11, 10):
            font_sub = _load_font(sz, bold=False)
            sb = draw.textbbox((0, 0), subtitle, font=font_sub)
            if sb[2] - sb[0] <= w - 20:
                break
        draw.text((10, 30), subtitle, fill=(165, 179, 196), font=font_sub)
    draw.rectangle([0, 0, w - 1, h + header_h - 1], outline=(48, 54, 61), width=1)
    return card


def _compose_grid(
    cards: list[Image.Image],
    cols: int,
    banner_title: str,
    banner_subtitle: str,
    *,
    footer: str = "",
) -> Image.Image:
    """Arrange equal-size cards into a labeled dark-mode showcase figure."""
    pad = 14
    banner_h = 68
    footer_h = 34 if footer else 0
    rows = math.ceil(len(cards) / cols)
    cw, ch = cards[0].size
    total_w = cols * cw + (cols + 1) * pad
    total_h = banner_h + rows * ch + (rows + 1) * pad + footer_h
    canvas = Image.new("RGB", (total_w, total_h), (13, 17, 23))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, total_w, banner_h], fill=(22, 27, 34))
    draw.line([0, banner_h - 1, total_w, banner_h - 1], fill=(48, 54, 61), width=1)
    draw.text(
        (pad, 12), banner_title, fill=(245, 248, 252), font=_load_font(22, bold=True)
    )
    draw.text((pad, 41), banner_subtitle, fill=(148, 163, 184), font=_load_font(13))
    for idx, card in enumerate(cards):
        r, c = divmod(idx, cols)
        x = pad + c * (cw + pad)
        y = banner_h + pad + r * (ch + pad)
        canvas.paste(card, (x, y))
    if footer:
        draw.text(
            (pad, total_h - footer_h + 8),
            footer,
            fill=(158, 174, 192),
            font=_load_font(12),
        )
    return canvas


def _draw_loss_plot(
    losses: list[float],
    trans_mm: list[float],
    rot_deg: list[float],
    width: int,
    height: int,
) -> np.ndarray:
    """Render a crisp convergence plot using PIL."""
    img = Image.new("RGB", (width, height), (18, 22, 29))
    draw = ImageDraw.Draw(img)
    font = _load_font(12)
    font_b = _load_font(13, bold=True)
    ml, mr, mt, mb = 48, 18, 34, 34
    pw, ph = width - ml - mr, height - mt - mb

    draw.rectangle([ml, mt, ml + pw, mt + ph], fill=(13, 17, 23), outline=(56, 66, 78))
    for frac in (0.25, 0.5, 0.75):
        y = int(mt + ph * frac)
        draw.line([ml, y, ml + pw, y], fill=(32, 39, 49), width=1)

    def _plot_series(vals: list[float], color: tuple[int, int, int]) -> None:
        vmax = max(vals[0], max(vals), 1e-6)
        pts = []
        n = max(len(vals) - 1, 1)
        for i, v in enumerate(vals):
            x = ml + int(pw * i / n)
            y = mt + ph - int(ph * min(max(v / vmax, 0.0), 1.0))
            pts.append((x, y))
        draw.line(pts, fill=color, width=3)

    _plot_series(losses, (88, 166, 255))
    _plot_series(trans_mm, (63, 185, 80))
    _plot_series(rot_deg, (240, 136, 62))

    draw.text(
        (ml, 8), "Normalized Optimization Progress", fill=(235, 240, 246), font=font_b
    )
    draw.text((ml, mt + ph + 8), "Iter 0", fill=(150, 160, 175), font=font)
    draw.text(
        (ml + pw - 52, mt + ph + 8),
        f"Iter {len(losses) - 1}",
        fill=(150, 160, 175),
        font=font,
    )
    draw.text((6, mt), "100%", fill=(150, 160, 175), font=font)
    draw.text((16, mt + ph - 12), "0%", fill=(150, 160, 175), font=font)

    legend_y = mt + 10
    legend = [
        (f"L1 Loss: {losses[0]:.3f} -> {losses[-1]:.4f}", (88, 166, 255)),
        (f"Trans Err: {trans_mm[0]:.1f} -> {trans_mm[-1]:.2f} mm", (63, 185, 80)),
        (f"Rot Err: {rot_deg[0]:.1f} -> {rot_deg[-1]:.2f} deg", (240, 136, 62)),
    ]
    for idx, (text, color) in enumerate(legend):
        ly = legend_y + idx * 20
        draw.rectangle([ml + 12, ly + 4, ml + 24, ly + 12], fill=color)
        draw.text((ml + 30, ly), text, fill=(225, 232, 240), font=font)
    return np.asarray(img)


# ---------------------------------------------------------------------------
# Stage 1: Rendering Approaches, Relighting & Mirror Reflections
# ---------------------------------------------------------------------------


def _run_approach_case(
    ply_path: Path,
    case_name: str,
    out_dir: Path,
) -> dict[str, Any]:
    """Render one approach/shading configuration in an isolated process."""
    cases: dict[str, dict[str, Any]] = {
        "splatting": {
            "title": "1A. SPLATTING (captured_sh)",
            "subtitle": "Fast CUDA raster | no 3DGS reflection or relighting",
            "badge": "RASTER",
            "render_cfg": RenderCfg.for_gaussian(
                renderer="fast-rt",
                spp=16,
                denoising=DenoisingCfg(window="off", offscreen="dlss"),
                tone_mapping_enabled=True,
                tone_mapping_type="aces",
                gaussian=GaussianRenderCfg(
                    enabled=True,
                    approach="splatting",
                    shading_mode="captured_sh",
                ),
            ),
        },
        "hybrid_rt_captured": {
            "title": "1B. HYBRID_RTX (captured_sh)",
            "subtitle": "Primary raster + OptiX proxies -> mirror reflection & shadows",
            "badge": "HYBRID RTX",
            "render_cfg": RenderCfg.for_gaussian(
                renderer="fast-rt",
                spp=16,
                denoising=DenoisingCfg(window="off", offscreen="dlss"),
                tone_mapping_enabled=True,
                tone_mapping_type="aces",
                gaussian=GaussianRenderCfg(
                    enabled=True,
                    approach="hybrid_ray_tracing",
                    shading_mode="captured_sh",
                    proxy_sigma_scale=1.1,
                ),
            ),
        },
        "hybrid_rt_relight": {
            "title": "1C. HYBRID_RTX (relight + GI)",
            "subtitle": "approximate_lambert + indirect lighting + mirror reflections",
            "badge": "RELIGHT",
            "render_cfg": RenderCfg.for_gaussian(
                renderer="fast-rt",
                spp=16,
                denoising=DenoisingCfg(window="off", offscreen="dlss"),
                tone_mapping_enabled=True,
                tone_mapping_type="aces",
                gaussian=GaussianRenderCfg(
                    enabled=True,
                    approach="hybrid_ray_tracing",
                    shading_mode="approximate_lambert",
                    indirect_lighting_enabled=True,
                    relighting_intensity=1.0,
                    relighting_ambient=0.05,
                    relighting_blend=1.0,
                    use_normal_confidence=False,
                    proxy_sigma_scale=1.1,
                ),
            ),
        },
        "ray_tracing_relight": {
            "title": "1D. RAY_TRACING (relight + GI)",
            "subtitle": "Full volumetric 3DGS ray transport + DLSS RR + GI",
            "badge": "FULL RTX",
            "render_cfg": RenderCfg.for_gaussian(
                renderer="fast-rt",
                spp=16,
                denoising=DenoisingCfg(window="off", offscreen="dlss"),
                tone_mapping_enabled=True,
                tone_mapping_type="aces",
                gaussian=GaussianRenderCfg(
                    enabled=True,
                    approach="ray_tracing",
                    shading_mode="approximate_lambert",
                    indirect_lighting_enabled=True,
                    relighting_intensity=1.0,
                    relighting_ambient=0.05,
                    relighting_blend=1.0,
                    use_normal_confidence=False,
                    use_trace_threshold=False,
                ),
            ),
        },
    }
    spec = cases[case_name]
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            visualization=VisualizationCfg(backend="none"),
            num_envs=1,
            device="cpu",
            enable_ground_plane=False,
            enable_entity_gizmo=False,
            startup_summary="off",
            render_cfg=spec["render_cfg"],
        )
    )
    try:
        # Dramatic dual-tone studio lighting (warm amber left key + cool cobalt right rim).
        sim.add_light(
            LightCfg(
                uid="key_warm",
                light_type="point",
                color=(1.0, 0.56, 0.20),
                intensity=42.0,
                radius=10.0,
                enable_shadow=True,
                init_pos=(-1.35, -1.05, 1.38),
            )
        )
        sim.add_light(
            LightCfg(
                uid="fill_cool",
                light_type="point",
                color=(0.20, 0.56, 1.0),
                intensity=20.0,
                radius=10.0,
                enable_shadow=True,
                init_pos=(1.35, -0.55, 0.95),
            )
        )
        # Satin slate studio floor so cast shadows from the 3DGS sculpture stand out cleanly.
        sim.add_visual_object(
            VisualObjectCfg(
                uid="floor",
                shape=CubeCfg(
                    size=(5.5, 5.5, 0.04),
                    visual_material=VisualMaterialCfg(
                        base_color=[0.26, 0.29, 0.35, 1.0],
                        metallic=0.08,
                        roughness=0.58,
                    ),
                ),
                init_pos=(0.0, 0.0, -0.02),
            )
        )
        # Polished mirror backdrop positioned so the sculpture and its full reflection separate cleanly.
        sim.add_visual_object(
            VisualObjectCfg(
                uid="mirror_wall",
                shape=CubeCfg(
                    size=(2.8, 0.05, 1.45),
                    visual_material=VisualMaterialCfg(
                        base_color=[0.95, 0.96, 1.0, 1.0],
                        metallic=0.99,
                        roughness=0.015,
                    ),
                ),
                init_pos=(0.15, 0.62, 0.72),
            )
        )
        # Reference metallic monolith beside the 3DGS sculpture.
        sim.add_visual_object(
            VisualObjectCfg(
                uid="chrome_pillar",
                shape=CubeCfg(
                    size=(0.22, 0.22, 0.44),
                    visual_material=VisualMaterialCfg(
                        base_color=[0.85, 0.88, 0.94, 1.0],
                        metallic=0.94,
                        roughness=0.05,
                    ),
                ),
                init_pos=(0.52, -0.05, 0.22),
            )
        )
        # Main 3DGS sculpture positioned left-of-center so its mirror reflection appears cleanly on the right.
        sim.add_visual_object(
            VisualObjectCfg(
                uid="sculpture",
                init_pos=(-0.32, -0.20, 0.42),
                visuals=GaussianSplatCfg(file_path=str(ply_path)),
            )
        )
        camera = sim.add_sensor(
            CameraCfg(
                uid="studio_cam",
                width=480,
                height=360,
                intrinsics=(410.0, 410.0, 240.0, 180.0),
                enable_color=True,
                enable_depth=True,
                extrinsics=CameraCfg.ExtrinsicsCfg(
                    eye=(1.05, -1.45, 0.76),
                    target=(-0.08, 0.22, 0.40),
                ),
            )
        )
        sim.prepare()
        sim.set_emission_light(color=(0.08, 0.10, 0.16), intensity=0.14)
        # Warm up a few frames so DLSS RR temporal history stabilizes cleanly.
        for _ in range(8):
            sim.render_camera_group([camera.group_id])
        camera.update(fetch_only=True)
        rgb = camera.get_data()["color"][0, ..., :3].cpu().numpy()
        meta = camera.capture_metadata
        img_path = out_dir / f"_stage1_{case_name}.png"
        Image.fromarray(rgb).save(img_path)
        return {
            "case": case_name,
            "image": str(img_path),
            "title": spec["title"],
            "subtitle": spec["subtitle"],
            "badge": spec["badge"],
            "gaussian_approach": meta["gaussian_approach"],
            "gaussian_shading_mode": meta["gaussian_shading_mode"],
            "renderer": meta["renderer"],
            "mean_rgb": [round(float(x), 2) for x in rgb.mean(axis=(0, 1))],
        }
    finally:
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()


# ---------------------------------------------------------------------------
# Stage 2: Geometry Outputs (RGB, Normal, Entity ID Mask) & Depth Threshold
# ---------------------------------------------------------------------------


def _run_geometry_case(
    sculpture_ply: Path,
    veil_ply: Path,
    usd_orb: Path,
    threshold: float,
    out_dir: Path,
) -> dict[str, Any]:
    """Capture color, depth, world normal, and Entity ID mask at one threshold."""
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            visualization=VisualizationCfg(backend="none"),
            num_envs=1,
            device="cpu",
            enable_ground_plane=False,
            enable_entity_gizmo=False,
            startup_summary="off",
            render_cfg=RenderCfg.for_gaussian(
                renderer="fast-rt",
                spp=16,
                denoising=DenoisingCfg(window="off", offscreen="optix"),
                tone_mapping_enabled=True,
                tone_mapping_type="aces",
                gaussian=GaussianRenderCfg(
                    enabled=True,
                    approach="splatting",
                    depth_opacity_threshold=threshold,
                ),
            ),
        )
    )
    try:
        sim.add_light(
            LightCfg(
                uid="sun",
                light_type="point",
                color=(1.0, 0.96, 0.90),
                intensity=48.0,
                init_pos=(0.8, -1.6, 1.8),
            )
        )
        floor = sim.add_visual_object(
            VisualObjectCfg(
                uid="floor",
                shape=CubeCfg(
                    size=(4.0, 4.0, 0.04),
                    visual_material=VisualMaterialCfg(
                        base_color=[0.35, 0.38, 0.44, 1.0], roughness=0.75
                    ),
                ),
                init_pos=(0.0, 0.0, -0.02),
            )
        )
        sculpture = sim.add_visual_object(
            VisualObjectCfg(
                uid="gs_sculpture",
                init_pos=(-0.22, 0.20, 0.42),
                visuals=GaussianSplatCfg(file_path=str(sculpture_ply)),
            )
        )
        veil = sim.add_visual_object(
            VisualObjectCfg(
                uid="gs_veil",
                init_pos=(-0.22, -0.58, 0.42),
                visuals=GaussianSplatCfg(file_path=str(veil_ply)),
            )
        )
        mesh_cube = sim.add_rigid_object(
            RigidObjectCfg(
                uid="mesh_cube",
                body_type="static",
                init_pos=(0.45, 0.10, 0.24),
                shape=CubeCfg(
                    size=(0.30, 0.30, 0.48),
                    visual_material=VisualMaterialCfg(
                        base_color=[0.85, 0.55, 0.22, 1.0], roughness=0.35
                    ),
                ),
            )
        )
        imported = sim.add_usd(
            UsdImportCfg(name="usd_orb", source=UsdSourceCfg(file_path=str(usd_orb)))
        )
        usd_orb_asset = imported["/EmeraldOrb"]
        camera = sim.add_sensor(
            CameraCfg(
                uid="geom_cam",
                width=448,
                height=336,
                intrinsics=(380.0, 380.0, 224.0, 168.0),
                enable_color=True,
                enable_depth=True,
                enable_normal=True,
                enable_mask=True,
                extrinsics=CameraCfg.ExtrinsicsCfg(
                    eye=(0.08, -1.65, 0.62),
                    target=(0.06, 0.05, 0.36),
                ),
            )
        )
        sim.prepare()
        sim.enable_physics(False)
        sim.set_emission_light(color=(0.16, 0.20, 0.27), intensity=0.28)
        sim.render_camera_group([camera.group_id])
        camera.update(fetch_only=True)
        data = camera.get_data()
        tag = f"{int(round(threshold * 100)):02d}"
        rgb = data["color"][0, ..., :3].cpu().numpy()
        depth = data["depth"][0].cpu().numpy()
        normal = data["normal"][0].cpu().numpy()
        mask = data["mask"][0].cpu().numpy()

        np.save(out_dir / f"_stage2_depth_{tag}.npy", depth)
        Image.fromarray(rgb).save(out_dir / f"_stage2_rgb_{tag}.png")
        Image.fromarray(_colorize_normals(normal)).save(
            out_dir / f"_stage2_normal_{tag}.png"
        )
        id_groups = [
            (
                "3DGS Sculpture (VisualObject)",
                sculpture.get_render_ids()[0].tolist(),
                (255, 112, 77),
            ),
            (
                "3DGS Translucent Veil",
                veil.get_render_ids()[0].tolist(),
                (56, 217, 245),
            ),
            (
                "USD 3DGS Orb (RigidObject)",
                usd_orb_asset.get_render_ids()[0].tolist(),
                (68, 214, 118),
            ),
            (
                "Mesh Pillar (RigidObject)",
                mesh_cube.get_render_ids()[0].tolist(),
                (245, 196, 62),
            ),
            ("Floor", floor.get_render_ids()[0].tolist(), (74, 85, 104)),
        ]
        mask_rgb = _colorize_mask(mask, id_groups)
        Image.fromarray(mask_rgb).save(out_dir / f"_stage2_mask_{tag}.png")

        meta = camera.capture_metadata
        return {
            "threshold": threshold,
            "tag": tag,
            "gaussian_approach": meta["gaussian_approach"],
            "depth_opacity_threshold": meta.get("depth_opacity_threshold"),
            "supported_outputs": list(
                camera.get_gaussian_capabilities()["supported_outputs"]
            ),
            "render_ids": {label: ids for label, ids, _ in id_groups},
        }
    finally:
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()


# ---------------------------------------------------------------------------
# Stage 3: Per-Camera GaussianSortMode (Depth vs Radial)
# ---------------------------------------------------------------------------


def _run_sort_stage(sort_ply: Path, out_dir: Path) -> dict[str, Any]:
    """Compare view-Z depth sorting against radial sorting on off-axis overlapping splats."""
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            visualization=VisualizationCfg(backend="none"),
            num_envs=1,
            device="cpu",
            enable_ground_plane=False,
            enable_entity_gizmo=False,
            startup_summary="off",
            render_cfg=RenderCfg.for_gaussian(
                renderer="fast-rt",
                spp=1,
                denoising=DenoisingCfg(window="off", offscreen="off"),
                gaussian=GaussianRenderCfg(enabled=True, approach="splatting"),
            ),
        )
    )
    try:
        sim.add_visual_object(
            VisualObjectCfg(
                uid="sort_pair",
                visuals=GaussianSplatCfg(file_path=str(sort_ply)),
            )
        )
        # Wide-FOV camera (~102 deg horizontal) to accentuate view-Z vs radial divergence.
        camera = sim.add_sensor(
            CameraCfg(
                uid="wide_cam",
                width=448,
                height=336,
                intrinsics=(185.0, 185.0, 224.0, 168.0),
                enable_color=True,
                enable_depth=True,
                gaussian_sort_mode="depth",
                extrinsics=CameraCfg.ExtrinsicsCfg(
                    eye=(0.0, -1.50, 0.70),
                    target=(0.0, 0.0, 0.70),
                ),
            )
        )
        sim.prepare()
        sim.set_emission_light(color=(0.06, 0.08, 0.12), intensity=0.10)
        sim.render_camera_group([camera.group_id])
        camera.update(fetch_only=True)
        rgb_depth = camera.get_data()["color"][0, ..., :3].cpu().numpy()
        mode_before = camera.get_gaussian_sort_mode()

        # Live runtime switch to radial sorting via EmbodiChain Camera API.
        camera.set_gaussian_sort_mode("radial")
        mode_after = camera.get_gaussian_sort_mode()
        sim.render_camera_group([camera.group_id])
        camera.update(fetch_only=True)
        rgb_radial = camera.get_data()["color"][0, ..., :3].cpu().numpy()
        meta_radial = camera.capture_metadata

        # Reset restores the configured default ("depth").
        camera.reset()
        mode_reset = camera.get_gaussian_sort_mode()

        diff = np.abs(
            rgb_depth.astype(np.float32) - rgb_radial.astype(np.float32)
        ).mean(axis=-1)
        diff_vis = _colorize_turbo(diff, 0.0, max(float(diff.max()), 1.0))

        cards = [
            _label_tile(
                rgb_depth,
                "3A. Depth Sort (view-Z)",
                "Cyan outer splats have smaller view-Z -> drawn in front",
                badge="DEPTH",
            ),
            _label_tile(
                rgb_radial,
                "3B. Radial Sort (Euclidean)",
                "Orange inner splats have smaller radial distance -> flip to front",
                badge="RADIAL",
            ),
            _label_tile(
                diff_vis,
                "3C. |Depth - Radial| Difference",
                f"Max channel diff = {diff.max():.1f} / 255 | Center pair unchanged",
                badge="DIFF",
            ),
        ]
        panel = _compose_grid(
            cards,
            cols=3,
            banner_title="Panel 3: Per-Camera GaussianSortMode (Depth vs Radial)",
            banner_subtitle="CameraCfg(gaussian_sort_mode='depth') -> live camera.set_gaussian_sort_mode('radial') -> camera.reset()",
            footer=f"Verified modes: init={mode_before}, switched={mode_after}, reset={mode_reset} | metadata={meta_radial['gaussian_sort_modes']}",
        )
        panel_path = out_dir / "panel_3_sort_mode_depth_vs_radial.png"
        panel.save(panel_path)
        return {
            "panel": str(panel_path),
            "mode_before": list(mode_before),
            "mode_after": list(mode_after),
            "mode_reset": list(mode_reset),
            "max_diff": round(float(diff.max()), 2),
            "mean_diff": round(float(diff.mean()), 3),
        }
    finally:
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()


# ---------------------------------------------------------------------------
# Stage 4: Differentiable CUDA 3DGS Pose & Appearance Fitting
# ---------------------------------------------------------------------------


def _run_differentiable_stage(sculpture_ply: Path, out_dir: Path) -> dict[str, Any]:
    """Fit a perturbed 6-DoF SE(3) pose and RGB color gain via bind_gaussian_capture()."""
    from dexsim.render.gaussian import (
        GaussianAttributeOverride,
        GaussianCameras,
        GaussianCaptureInputs,
        se3_exp,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("Differentiable Gaussian capture requires CUDA.")

    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            visualization=VisualizationCfg(backend="none"),
            num_envs=1,
            device="cpu",
            enable_ground_plane=False,
            enable_entity_gizmo=False,
            startup_summary="off",
            render_cfg=RenderCfg.for_gaussian(
                renderer="fast-rt",
                spp=1,
                denoising=DenoisingCfg(window="off", offscreen="off"),
                gaussian=GaussianRenderCfg(
                    enabled=True,
                    approach="splatting",
                    capture_memory_limit_bytes=128 * 1024 * 1024,
                ),
            ),
        )
    )
    try:
        sculpture = sim.add_visual_object(
            VisualObjectCfg(
                uid="fit_target",
                init_pos=(0.0, 0.0, 0.55),
                visuals=GaussianSplatCfg(file_path=str(sculpture_ply)),
            )
        )
        sim.prepare()
        binding = sim.bind_gaussian_capture([sculpture])
        target_path = binding.layout.paths[0]
        arena = sim._spawn_scene.arena_names[0]

        # Build two calibrated pinhole views (front + elevated 3/4 view) for well-conditioned 6-DoF fitting.
        w, h = 320, 240
        fx = fy = 280.0
        cx, cy = w * 0.5, h * 0.5
        K_single = torch.tensor(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
            device="cuda",
        )

        def _look_at_world_to_optical(
            eye: tuple[float, float, float], center: tuple[float, float, float]
        ) -> torch.Tensor:
            e = np.asarray(eye, dtype=np.float64)
            c = np.asarray(center, dtype=np.float64)
            z_opt = c - e
            z_opt /= np.linalg.norm(z_opt)
            up = np.array([0.0, 0.0, 1.0])
            x_opt = np.cross(z_opt, up)
            x_opt /= np.linalg.norm(x_opt)
            y_opt = np.cross(z_opt, x_opt)
            R_w2o = np.vstack((x_opt, y_opt, z_opt))
            t_w2o = -R_w2o @ e
            mat = np.eye(4, dtype=np.float32)
            mat[:3, :3] = R_w2o
            mat[:3, 3] = t_w2o
            return torch.tensor(mat, dtype=torch.float32, device="cuda")

        world_to_optical = torch.stack(
            [
                _look_at_world_to_optical((0.0, -1.25, 0.65), (0.0, 0.0, 0.55)),
                _look_at_world_to_optical((0.95, -0.85, 0.95), (0.0, 0.0, 0.55)),
            ],
            dim=0,
        )
        cameras = GaussianCameras(
            K=K_single.unsqueeze(0).repeat(2, 1, 1),
            world_to_optical=world_to_optical,
            width=w,
            height=h,
            arenas=(arena, arena),
        )

        gt_pose = binding.initial_object_to_world(device="cuda").detach().clone()
        with torch.no_grad():
            gt_capture = binding.capture(
                GaussianCaptureInputs(cameras=cameras, object_to_world=gt_pose)
            )
            gt_rgb = gt_capture.rgb.detach().clone()

        # Perturb both 6-DoF SE(3) pose (translation + ~24 deg rotation) and RGB gain.
        init_rot = Rotation.from_euler(
            "xyz", [18.0, -14.0, 20.0], degrees=True
        ).as_matrix()
        init_delta = np.eye(4, dtype=np.float32)
        init_delta[:3, :3] = init_rot
        init_delta[:3, 3] = [0.11, -0.07, 0.09]
        base_pose = (
            torch.tensor(init_delta, dtype=torch.float32, device="cuda").unsqueeze(0)
            @ gt_pose
        )
        base_pose[:, :3, 3] = gt_pose[:, :3, 3] + torch.tensor(
            [[0.11, -0.07, 0.09]], dtype=torch.float32, device="cuda"
        )

        # Optimize twist in se(3) [tx, ty, tz, rx, ry, rz] and log color gain.
        twist = torch.zeros(
            (1, 6), dtype=torch.float32, device="cuda", requires_grad=True
        )
        log_gain = torch.tensor(
            [math.log(0.55), math.log(1.38), math.log(0.65)],
            dtype=torch.float32,
            device="cuda",
            requires_grad=True,
        )
        steps = 120
        optimizer = torch.optim.Adam(
            [{"params": [twist], "lr": 0.045}, {"params": [log_gain], "lr": 0.055}]
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=steps, eta_min=0.002
        )

        def _pose_errors(pred: torch.Tensor) -> tuple[float, float]:
            t_err_mm = float(
                torch.linalg.norm(pred[0, :3, 3] - gt_pose[0, :3, 3]).item() * 1000.0
            )
            r_rel = (pred[0, :3, :3] @ gt_pose[0, :3, :3].T).detach().cpu().numpy()
            trace = float(np.clip((np.trace(r_rel) - 1.0) * 0.5, -1.0, 1.0))
            r_err_deg = math.degrees(math.acos(trace))
            return t_err_mm, r_err_deg

        def _to_u8(tensor_rgb: torch.Tensor) -> np.ndarray:
            arr = tensor_rgb[0].detach().clamp(0.0, 1.0).cpu().numpy()
            # Apply sRGB gamma for display preview (capture tensor is linear RGB).
            arr = np.power(arr, 1.0 / 2.2)
            return np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)

        losses: list[float] = []
        trans_errs: list[float] = []
        rot_errs: list[float] = []
        init_rgb_u8: np.ndarray | None = None
        final_rgb_u8: np.ndarray | None = None

        for step in range(steps + 1):
            optimizer.zero_grad()
            # Apply rigid delta about the object center for clean decoupled translation/rotation.
            delta = se3_exp(twist)
            center = base_pose[:, :3, 3:4]
            pred_pose = base_pose.clone()
            pred_pose[:, :3, :3] = delta[:, :3, :3] @ base_pose[:, :3, :3]
            pred_pose[:, :3, 3:4] = center + delta[:, :3, 3:4]
            gain = torch.exp(log_gain)
            override = GaussianAttributeOverride(target=target_path, color_gain=gain)
            out = binding.capture(
                GaussianCaptureInputs(
                    cameras=cameras,
                    object_to_world=pred_pose,
                    attributes=(override,),
                )
            )
            l1 = (out.rgb - gt_rgb).abs().mean()
            loss = l1 + 0.5 * (out.rgb - gt_rgb).pow(2).mean()
            t_mm, r_deg = _pose_errors(pred_pose)
            losses.append(float(l1.item()))
            trans_errs.append(t_mm)
            rot_errs.append(r_deg)
            if step == 0:
                init_rgb_u8 = _to_u8(out.rgb)
            if step == steps:
                final_rgb_u8 = _to_u8(out.rgb)
                break
            loss.backward()
            optimizer.step()
            scheduler.step()

        gt_rgb_u8 = _to_u8(gt_rgb)
        final_gain = [
            round(float(x), 3) for x in torch.exp(log_gain).detach().cpu().tolist()
        ]
        plot_rgb = _draw_loss_plot(losses, trans_errs, rot_errs, w, h)

        cards = [
            _label_tile(
                gt_rgb_u8,
                "4A. Ground-Truth Target",
                "Reference view (true pose, gain=[1.00, 1.00, 1.00])",
                badge="TARGET",
            ),
            _label_tile(
                init_rgb_u8,
                "4B. Initial Perturbed",
                f"Err: {trans_errs[0]:.1f}mm, {rot_errs[0]:.1f}deg | gain=[0.55,1.38,0.65]",
                badge="INIT",
            ),
            _label_tile(
                final_rgb_u8,
                f"4C. Fitted (Iter {steps})",
                f"Err: {trans_errs[-1]:.2f}mm, {rot_errs[-1]:.2f}deg | gain=[{final_gain[0]:.2f},{final_gain[1]:.2f},{final_gain[2]:.2f}]",
                badge="CONVERGED",
            ),
            _label_tile(
                plot_rgb,
                "4D. Autograd Curve",
                f"L1: {losses[0]:.4f} -> {losses[-1]:.5f} (2-view CUDA Adam)",
                badge="GRADIENT",
            ),
        ]
        panel = _compose_grid(
            cards,
            cols=4,
            banner_title="Panel 4: Differentiable CUDA 3DGS Pose & Color-Gain Fitting",
            banner_subtitle="SimulationManager.bind_gaussian_capture([visual]) -> se3_exp + GaussianAttributeOverride -> PyTorch Adam",
            footer=f"Capabilities: fields={list(binding.capabilities.differentiable_fields)} | outputs={list(binding.capabilities.outputs)}",
        )
        panel_path = out_dir / "panel_4_differentiable_fitting.png"
        panel.save(panel_path)
        return {
            "panel": str(panel_path),
            "initial_l1": round(losses[0], 5),
            "final_l1": round(losses[-1], 5),
            "initial_trans_err_mm": round(trans_errs[0], 2),
            "final_trans_err_mm": round(trans_errs[-1], 3),
            "initial_rot_err_deg": round(rot_errs[0], 2),
            "final_rot_err_deg": round(rot_errs[-1], 3),
            "fitted_color_gain": final_gain,
            "differentiable_fields": list(binding.capabilities.differentiable_fields),
        }
    finally:
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()


# ---------------------------------------------------------------------------
# Panel composition & multi-process orchestration
# ---------------------------------------------------------------------------


def _run_worker(args: list[str], out_json: Path) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        *args,
        "--result-json",
        str(out_json),
    ]
    completed = subprocess.run(cmd, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            f"Showcase stage failed ({completed.returncode}): {' '.join(args)}"
        )
    return json.loads(out_json.read_text())


def _compose_panel_1(results: list[dict[str, Any]], out_dir: Path) -> Path:
    cards = [
        _label_tile(
            np.asarray(Image.open(item["image"])),
            item["title"],
            item["subtitle"],
            badge=item["badge"],
        )
        for item in results
    ]
    panel = _compose_grid(
        cards,
        cols=2,
        banner_title="Panel 1: DexSim 0.7.0 3DGS Approaches, Relighting & Mirror Reflections",
        banner_subtitle="EmbodiChain RenderCfg.for_gaussian() + GaussianRenderCfg(approach=..., shading_mode=..., indirect_lighting_enabled=...)",
        footer="Dual-tone lights (warm left key + cool right fill) | Chrome mirror wall behind sculpture | Note reflections & shadows in RTX modes",
    )
    path = out_dir / "panel_1_approaches_relighting.png"
    panel.save(path)
    return path


def _compose_panel_2(
    res_low: dict[str, Any], res_def: dict[str, Any], out_dir: Path
) -> Path:
    rgb = np.asarray(Image.open(out_dir / f"_stage2_rgb_{res_def['tag']}.png"))
    normal = np.asarray(Image.open(out_dir / f"_stage2_normal_{res_def['tag']}.png"))
    mask = np.asarray(Image.open(out_dir / f"_stage2_mask_{res_def['tag']}.png"))
    d_low = np.load(out_dir / f"_stage2_depth_{res_low['tag']}.npy")
    d_def = np.load(out_dir / f"_stage2_depth_{res_def['tag']}.npy")

    invalid_low = (~np.isfinite(d_low)) | (d_low <= 0.0) | (d_low > 10.0)
    invalid_def = (~np.isfinite(d_def)) | (d_def <= 0.0) | (d_def > 10.0)
    d_low_rgb = _colorize_turbo(d_low, 0.8, 3.0, invalid_mask=invalid_low)
    d_def_rgb = _colorize_turbo(d_def, 0.8, 3.0, invalid_mask=invalid_def)

    both_valid = (~invalid_low) & (~invalid_def)
    d_diff = np.where(both_valid, np.abs(d_def - d_low), 0.0)
    d_diff_rgb = _colorize_turbo(d_diff, 0.0, 0.8, invalid_mask=~both_valid)

    cards = [
        _label_tile(
            rgb,
            "2A. Composited RGB",
            "Translucent cyan 3DGS veil + 3DGS sculpture + USD 3DGS orb + mesh",
            badge="COLOR",
        ),
        _label_tile(
            normal,
            "2B. World-Space Normal",
            "Authored 3DGS normals seamlessly composited with mesh normals",
            badge="NORMAL",
        ),
        _label_tile(
            mask,
            "2C. Entity ID Mask",
            "Orange=GS Sculpture | Green=USD GS Orb | Yellow=Mesh | Slate=Floor",
            badge="MASK",
        ),
        _label_tile(
            d_low_rgb,
            "2D. Depth (threshold = 0.10)",
            "Low threshold locks onto translucent cyan veil in foreground (~1.1 m)",
            badge="T = 0.10",
        ),
        _label_tile(
            d_def_rgb,
            "2E. Depth (threshold = 0.50)",
            "Default 0.50 punches cleanly through veil to opaque sculpture (~1.8 m)",
            badge="T = 0.50",
        ),
        _label_tile(
            d_diff_rgb,
            "2F. |Depth(0.50) - Depth(0.10)|",
            f"Max shift = {float(d_diff.max()):.2f} m across translucent veil",
            badge="SHIFT",
        ),
    ]
    panel = _compose_grid(
        cards,
        cols=3,
        banner_title="Panel 2: 3DGS Geometry Outputs (Normal / Entity ID Mask) & Depth Threshold",
        banner_subtitle="CameraCfg(enable_depth=True, enable_normal=True, enable_mask=True) + VisualObject/RigidObject.get_render_ids()",
        footer=f"Supported outputs: {', '.join(res_def['supported_outputs'])} | FastRT native USD 3DGS orb included",
    )
    path = out_dir / "panel_2_geometry_and_depth_threshold.png"
    panel.save(path)
    return path


def _compose_overview(panel_paths: list[Path], out_dir: Path) -> Path:
    """Stack all four showcase panels into one overview preview image."""
    target_w = 1360
    resized: list[Image.Image] = []
    for p in panel_paths:
        img = Image.open(p)
        scale = target_w / img.width
        resized.append(
            img.resize(
                (target_w, int(round(img.height * scale))), Image.Resampling.LANCZOS
            )
        )
    pad = 16
    total_h = sum(im.height for im in resized) + pad * (len(resized) + 1)
    canvas = Image.new("RGB", (target_w + 2 * pad, total_h), (9, 12, 16))
    y = pad
    for im in resized:
        canvas.paste(im, (pad, y))
        y += im.height + pad
    overview_path = out_dir / "overview_dashboard.png"
    canvas.save(overview_path)
    return overview_path


def main() -> None:
    """Run the DexSim 0.7.0 3DGS capability showcase and write annotated previews."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/gaussian_rendering_showcase"),
        help="Directory for rendered showcase panels and report.json.",
    )
    parser.add_argument(
        "--stage",
        choices=["all", "approach", "geometry", "sorting", "differentiable"],
        default="all",
        help="Internal worker selector or standalone showcase stage.",
    )
    parser.add_argument("--case", default="splatting", help="Approach sub-case name.")
    parser.add_argument(
        "--threshold", type=float, default=0.5, help="Depth opacity threshold."
    )
    parser.add_argument("--ply", type=Path, help="Optional custom PLY for sculpture.")
    parser.add_argument("--veil-ply", type=Path)
    parser.add_argument("--usd-orb", type=Path)
    parser.add_argument("--sort-ply", type=Path)
    parser.add_argument("--result-json", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    if args.stage != "all":
        if args.stage == "approach":
            result = _run_approach_case(args.ply, args.case, args.output)
        elif args.stage == "geometry":
            result = _run_geometry_case(
                args.ply, args.veil_ply, args.usd_orb, args.threshold, args.output
            )
        elif args.stage == "sorting":
            result = _run_sort_stage(args.sort_ply, args.output)
        else:
            result = _run_differentiable_stage(args.ply, args.output)
        if args.result_json is not None:
            args.result_json.write_text(json.dumps(result, indent=2))
        else:
            print(json.dumps(result, indent=2), flush=True)
        return

    with tempfile.TemporaryDirectory(prefix="embodichain-3dgs-showcase-") as tmp:
        tmp_dir = Path(tmp)
        sculpture_ply = args.ply or (tmp_dir / "sculpture.ply")
        if args.ply is None:
            _build_sculpture_ply(sculpture_ply)
        veil_ply = tmp_dir / "veil.ply"
        _build_translucent_veil_ply(veil_ply)
        usd_orb = _build_usd_orb_asset(tmp_dir)
        sort_ply = tmp_dir / "sort_pair.ply"
        _build_sort_pair_ply(sort_ply)

        print(
            "[1/4] Rendering 3DGS approaches, relighting, and reflections...",
            flush=True,
        )
        approach_results = [
            _run_worker(
                [
                    "--stage",
                    "approach",
                    "--case",
                    name,
                    "--ply",
                    str(sculpture_ply),
                    "--output",
                    str(args.output),
                ],
                tmp_dir / f"approach_{name}.json",
            )
            for name in (
                "splatting",
                "hybrid_rt_captured",
                "hybrid_rt_relight",
                "ray_tracing_relight",
            )
        ]
        panel_1 = _compose_panel_1(approach_results, args.output)

        print(
            "[2/4] Rendering 3DGS normal/mask geometry outputs & depth thresholds...",
            flush=True,
        )
        geom_low = _run_worker(
            [
                "--stage",
                "geometry",
                "--threshold",
                "0.10",
                "--ply",
                str(sculpture_ply),
                "--veil-ply",
                str(veil_ply),
                "--usd-orb",
                str(usd_orb),
                "--output",
                str(args.output),
            ],
            tmp_dir / "geom_10.json",
        )
        geom_def = _run_worker(
            [
                "--stage",
                "geometry",
                "--threshold",
                "0.50",
                "--ply",
                str(sculpture_ply),
                "--veil-ply",
                str(veil_ply),
                "--usd-orb",
                str(usd_orb),
                "--output",
                str(args.output),
            ],
            tmp_dir / "geom_50.json",
        )
        panel_2 = _compose_panel_2(geom_low, geom_def, args.output)

        print(
            "[3/4] Rendering Depth vs Radial per-camera Gaussian sort modes...",
            flush=True,
        )
        sort_result = _run_worker(
            [
                "--stage",
                "sorting",
                "--sort-ply",
                str(sort_ply),
                "--output",
                str(args.output),
            ],
            tmp_dir / "sorting.json",
        )
        panel_3 = Path(sort_result["panel"])

        print(
            "[4/4] Running differentiable CUDA 3DGS pose & color-gain fitting...",
            flush=True,
        )
        diff_result = _run_worker(
            [
                "--stage",
                "differentiable",
                "--ply",
                str(sculpture_ply),
                "--output",
                str(args.output),
            ],
            tmp_dir / "diff.json",
        )
        panel_4 = Path(diff_result["panel"])

        overview = _compose_overview([panel_1, panel_2, panel_3, panel_4], args.output)

        # Clean up temporary intermediate tiles inside output dir.
        for temp_file in args.output.glob("_stage*"):
            temp_file.unlink(missing_ok=True)

        report = {
            "overview": str(overview.resolve()),
            "panels": {
                "approaches_relighting": str(panel_1.resolve()),
                "geometry_and_depth_threshold": str(panel_2.resolve()),
                "sort_mode_depth_vs_radial": str(panel_3.resolve()),
                "differentiable_fitting": str(panel_4.resolve()),
            },
            "stage1_approaches": approach_results,
            "stage2_geometry": {"threshold_010": geom_low, "threshold_050": geom_def},
            "stage3_sorting": sort_result,
            "stage4_differentiable": diff_result,
        }
        report_path = args.output / "report.json"
        report_path.write_text(json.dumps(report, indent=2))
        print(
            f"Showcase complete! Previews saved under {args.output.resolve()}",
            flush=True,
        )


if __name__ == "__main__":
    main()
