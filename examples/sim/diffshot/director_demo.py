# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers.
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

"""Offline ray-traced Director's Cut demo for 16-spot differentiable shooting.

Renders a Full-HD (1920x1080, 30 fps) cinematic showcase using EmbodiChain's
offline path tracer (``renderer="rt"`` + OptiX denoising + ACES filmic tone
mapping) inside an enriched indoor NBA stadium with maple hardwood planks,
transmissive tempered-glass backboard, pebbled leather basketballs, and
physically based overhead LED area lighting.

Narrative structure (5 acts, ~38 s):
- **Act 0 (Opening Crane Reveal)**: Low-to-high orbital crane establishing the
  NBA arena, gleaming hardwood reflections, 16 glowing court spots, and G1.
- **Act 1 (4x4 GPU Convergence Wall)**: 16 parallel arenas evolving together
  across real optimization snapshots (``Iter 0 -> 12 -> 30 -> 55 -> 85 -> 134``)
  with live make counter and 16-curve convergence overlay.
- **Act 2 (Shared-Court 16-Arc Cathedral Dome)**: High crane orbit over one
  arena watching all 16 real 3D trajectories tighten from chaotic crimson sprays
  into a converged emerald parabolic dome entering the 45.7 cm rim.
- **Act 3 (Hero Shot Bullet-Time Swish)**: 0.35x hand-ball contact release
  orbit -> 0.65x ball-chase crane -> 0.22x 75-deg bullet-time orbit around the
  glass backboard & 16-segment hollow rim as the ball swishes cleanly.
- **Act 4 (16-Robot All-Around-The-World Wave Finale)**: All 16 Unitree G1s
  arranged around the half-court firing in a smooth left-to-right wave while
  the camera swoops into the rim for rapid-fire swishes + summary end card.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    ArticulationRootPropertiesCfg,
    JointDrivePropertiesCfg,
    MassPropertiesCfg,
    NewtonCollisionPropertiesCfg,
    NewtonPhysicsCfg,
    NewtonRigidBodyMaterialCfg,
    RenderCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
    RobotCfg,
    VisualObjectCfg,
)
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.sim.sensors import CameraCfg, ContactSensorCfg
from embodichain.lab.sim.shapes import CylinderCfg, SphereCfg

from .arena_assets import (
    add_deformable_cable_net,
    add_enriched_arena_lighting,
    add_enriched_arena_visuals,
    build_basketball_material,
    build_offline_rt_render_cfg,
    ensure_arena_textures,
)
from .diff_overhead_16spot import (
    DiffShotSpot,
    OVERHEAD_16_SPOTS,
    PELVIS_HEIGHT_M,
    _shooting_drive_maps,
)
from .scene import DiffShotSceneCfg, build_hoop_rim_cfg, resolve_unitree_g1_source
from .scoring import (
    SHOT_TYPE_BANK,
    SHOT_TYPE_RIM_IN,
    SHOT_TYPE_SWISH,
    HoopGeometryCfg,
    ShotScoreTracker,
)

__all__ = [
    "DirectorCamera",
    "assemble_final_film",
    "render_bullettime_cable_act",
    "render_compare_cut",
    "render_hero_acts",
    "render_lookdev_stills",
    "render_wall_act",
    "simulate_wave_cable_net",
]


def _font(size: int, bold: bool = True) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    candidates = (
        (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        )
        if bold
        else (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        )
    )
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _smootherstep(t: float) -> float:
    x = max(0.0, min(1.0, float(t)))
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


def _lerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    return (1.0 - t) * a + t * b


def _slerp_xyzw(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation for unit quaternions in ``(qx, qy, qz, qw)``."""
    q0 = q0 / max(1e-8, float(np.linalg.norm(q0)))
    q1 = q1 / max(1e-8, float(np.linalg.norm(q1)))
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        out = q0 + t * (q1 - q0)
        return out / max(1e-8, float(np.linalg.norm(out)))
    theta_0 = math.acos(max(-1.0, min(1.0, dot)))
    sin_0 = math.sin(theta_0)
    s0 = math.sin((1.0 - t) * theta_0) / sin_0
    s1 = math.sin(t * theta_0) / sin_0
    return (s0 * q0 + s1 * q1).astype(np.float32)


def _catmull_rom(
    p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, t: float
) -> np.ndarray:
    t2 = t * t
    t3 = t2 * t
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )


def _interp_qpos(rec_qpos: np.ndarray, t_step: float) -> np.ndarray:
    """Smoothly interpolate ``(T, ...)`` joint array at fractional step ``t_step``."""
    t_max = rec_qpos.shape[0] - 1
    u = max(0.0, min(float(t_max), float(t_step)))
    i0 = int(math.floor(u))
    i1 = min(t_max, i0 + 1)
    frac = u - i0
    return ((1.0 - frac) * rec_qpos[i0] + frac * rec_qpos[i1]).astype(np.float32)


def _interp_ball_pose(rec_ball: np.ndarray, t_step: float) -> np.ndarray:
    """Catmull-Rom position + SLERP quaternion interpolation for ``(T, 7)`` poses."""
    t_max = rec_ball.shape[0] - 1
    u = max(0.0, min(float(t_max), float(t_step)))
    i1 = int(math.floor(u))
    i2 = min(t_max, i1 + 1)
    i0 = max(0, i1 - 1)
    i3 = min(t_max, i2 + 1)
    frac = u - i1
    pos = _catmull_rom(
        rec_ball[i0, :3], rec_ball[i1, :3], rec_ball[i2, :3], rec_ball[i3, :3], frac
    )
    quat = _slerp_xyzw(rec_ball[i1, 3:7], rec_ball[i2, 3:7], frac)
    out = np.empty(7, dtype=np.float32)
    out[:3] = pos
    out[3:7] = quat
    return out


def _opengl_look_at(
    eye: np.ndarray,
    target: np.ndarray,
    up: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Build an OpenGL ``(4, 4)`` camera-to-world matrix (+Y up, -Z forward)."""
    eye_v = np.asarray(eye, dtype=np.float64)
    tgt_v = np.asarray(target, dtype=np.float64)
    up_v = np.asarray(up, dtype=np.float64)
    fwd = tgt_v - eye_v
    fn = float(np.linalg.norm(fwd))
    fwd = fwd / max(1e-8, fn)
    right = np.cross(fwd, up_v)
    rn = float(np.linalg.norm(right))
    if rn < 1e-6:
        right = np.cross(fwd, np.array([1.0, 0.0, 0.0]))
        rn = float(np.linalg.norm(right))
    right = right / max(1e-8, rn)
    true_up = np.cross(right, fwd)
    mat = np.eye(4, dtype=np.float32)
    mat[:3, 0] = right.astype(np.float32)
    mat[:3, 1] = true_up.astype(np.float32)
    mat[:3, 2] = (-fwd).astype(np.float32)
    mat[:3, 3] = eye_v.astype(np.float32)
    return mat


class DirectorCamera:
    """Smooth keyframe-driven cinematography wrapper around EmbodiChain ``Camera``."""

    def __init__(self, cam: Any, width: int, height: int) -> None:
        self.cam = cam
        self.width = width
        self.height = height

    def aim(
        self,
        eye: np.ndarray | tuple[float, float, float],
        target: np.ndarray | tuple[float, float, float],
        *,
        fov_x_deg: float = 62.0,
        env_ids: list[int] | None = None,
    ) -> None:
        pose = _opengl_look_at(np.asarray(eye), np.asarray(target))
        n = 1 if env_ids is None else len(env_ids)
        pose_t = torch.from_numpy(pose).unsqueeze(0).repeat(n, 1, 1)
        self.cam.set_local_pose(pose_t, env_ids=env_ids)
        fx = 0.5 * self.width / math.tan(math.radians(fov_x_deg * 0.5))
        intr = torch.tensor(
            [
                [
                    [fx, 0.0, self.width * 0.5],
                    [0.0, fx, self.height * 0.5],
                    [0.0, 0.0, 1.0],
                ]
            ],
            dtype=torch.float32,
        ).repeat(n, 1, 1)
        self.cam.set_intrinsics(intr, env_ids=env_ids)

    def aim_batched(
        self,
        eyes: np.ndarray,
        targets: np.ndarray,
        fov_x_deg: float = 64.0,
    ) -> None:
        n = eyes.shape[0]
        mats = np.stack(
            [_opengl_look_at(eyes[i], targets[i]) for i in range(n)], axis=0
        )
        self.cam.set_local_pose(torch.from_numpy(mats))
        fx = 0.5 * self.width / math.tan(math.radians(fov_x_deg * 0.5))
        intr = torch.tensor(
            [
                [
                    [fx, 0.0, self.width * 0.5],
                    [0.0, fx, self.height * 0.5],
                    [0.0, 0.0, 1.0],
                ]
            ],
            dtype=torch.float32,
        ).repeat(n, 1, 1)
        self.cam.set_intrinsics(intr)


# ----------------------------------------------------------------------------
# Frosted Cinema HUD & Overlay Compositors (1920x1080 crisp typography)
# ----------------------------------------------------------------------------


def _alpha_rect(
    img: Image.Image,
    xy: tuple[int, int, int, int],
    fill: tuple[int, int, int, int],
    outline: tuple[int, int, int, int] | None = None,
    radius: int = 12,
    width: int = 2,
) -> None:
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    d.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)
    img.alpha_composite(overlay)


def _text_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> int:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(math.ceil(bbox[2] - bbox[0]))


def _draw_top_pill(
    frame: np.ndarray,
    chapter: str,
    subtitle: str,
    *,
    badge: str | None = None,
    badge_rgb: tuple[int, int, int] = (34, 224, 142),
) -> np.ndarray:
    img = Image.fromarray(frame).convert("RGBA")
    w, _ = img.size
    measure = ImageDraw.Draw(img)
    f_ch = _font(25, bold=True)
    f_sub = _font(18, bold=False)
    f_badge = _font(23, bold=True)

    bx0 = w - 36
    badge_w = 0
    if badge:
        badge_w = max(210, _text_width(measure, badge, f_badge) + 52)
        bx0 = w - 36 - badge_w

    max_pill_x1 = (bx0 - 24) if badge else (w - 36)
    needed_w = max(
        _text_width(measure, chapter, f_ch), _text_width(measure, subtitle, f_sub)
    )
    pill_x1 = min(max_pill_x1, max(620, 58 + needed_w + 36))

    _alpha_rect(
        img,
        (36, 28, pill_x1, 116),
        fill=(10, 15, 26, 192),
        outline=(70, 130, 185, 165),
        radius=14,
        width=2,
    )
    draw = ImageDraw.Draw(img)
    draw.text((58, 40), chapter, fill=(242, 248, 255, 255), font=f_ch)
    draw.text((58, 76), subtitle, fill=(155, 208, 245, 255), font=f_sub)
    if badge:
        _alpha_rect(
            img,
            (bx0, 32, w - 36, 108),
            fill=(10, 18, 28, 204),
            outline=(*badge_rgb, 235),
            radius=14,
            width=3,
        )
        draw = ImageDraw.Draw(img)
        tw_b = _text_width(draw, badge, f_badge)
        tx_b = bx0 + (badge_w - tw_b) // 2
        draw.text((tx_b, 55), badge, fill=(*badge_rgb, 255), font=f_badge)
    return np.asarray(img.convert("RGB"))


def _draw_opening_title(
    frame: np.ndarray, alpha: float, *, meta: dict[str, Any] | None = None
) -> np.ndarray:
    """Clean cinema lower-third title card with smooth fade."""
    if alpha <= 0.01:
        return frame
    img = Image.fromarray(frame).convert("RGBA")
    w, h = img.size
    a_bg = int(195 * alpha)
    a_tx = int(255 * alpha)
    f1 = _font(24, bold=True)
    f2 = _font(44, bold=True)
    f3 = _font(21, bold=False)
    is_v2 = bool(meta and meta.get("shot_style") == "overhead_jumpshot_v2")
    l1 = "EMBODICHAIN  ×  DEXUNI ADJOINT"
    l2 = (
        "16-Spot Overhead Jump-Shot Optimization"
        if is_v2
        else "16-Spot Differentiable Basketball Shooting"
    )
    l3 = (
        "Rock-Steady Upright Torso  ·  End-Clamped Gooseneck Hold  ·  DexUni Cable Net  ·  Offline RT"
        if is_v2
        else "GPU Analytic MuJoCo Adjoint (condim=4)  ·  Zero Scripted Ball Velocity  ·  Offline Path Tracing"
    )
    measure = ImageDraw.Draw(img)
    box_x1 = min(
        w - 64,
        92
        + max(
            _text_width(measure, l1, f1),
            _text_width(measure, l2, f2),
            _text_width(measure, l3, f3),
        )
        + 48,
    )
    _alpha_rect(
        img,
        (64, h - 220, box_x1, h - 54),
        fill=(8, 13, 24, a_bg),
        outline=(55, 185, 240, int(190 * alpha)),
        radius=16,
        width=2,
    )
    draw = ImageDraw.Draw(img)
    draw.text((92, h - 202), l1, fill=(85, 220, 255, a_tx), font=f1)
    draw.text((92, h - 162), l2, fill=(248, 250, 255, a_tx), font=f2)
    draw.text((92, h - 102), l3, fill=(185, 212, 238, a_tx), font=f3)
    return np.asarray(img.convert("RGB"))


def _draw_convergence_inset(
    frame: np.ndarray,
    history: list[dict[str, Any]],
    active_iter: int,
    makes_now: int,
    total_spots: int,
) -> np.ndarray:
    """Overlay a sleek translucent 16-curve convergence chart in the bottom-right."""
    img = Image.fromarray(frame).convert("RGBA")
    w, h = img.size
    pw, ph = 560, 236
    x0, y0 = w - 36 - pw, h - 32 - ph
    x1, y1 = w - 36, h - 32
    _alpha_rect(
        img,
        (x0, y0, x1, y1),
        fill=(9, 14, 24, 208),
        outline=(70, 135, 195, 175),
        radius=14,
        width=2,
    )
    draw = ImageDraw.Draw(img)
    f_hdr = _font(17, bold=True)
    left_txt = f"ADJOINT CONVERGENCE  ·  ITER {active_iter:3d}"
    right_txt = f"MAKES: {makes_now:2d}/{total_spots}"
    rw = _text_width(draw, right_txt, f_hdr)
    draw.text((x0 + 18, y0 + 12), left_txt, fill=(230, 244, 255, 255), font=f_hdr)
    draw.text(
        (x1 - 18 - rw, y0 + 12),
        right_txt,
        fill=(45, 235, 150, 255) if makes_now == total_spots else (255, 185, 65, 255),
        font=f_hdr,
    )

    gx0, gy0, gx1, gy1 = x0 + 46, y0 + 44, x1 - 18, y1 - 28
    draw.rectangle([(gx0, gy0), (gx1, gy1)], outline=(60, 82, 110, 200), width=1)

    max_it = max(1, history[-1]["iter"])
    max_y = 4.6
    # Swish clearance horizontal reference (0.107 m)
    sy = gy1 - int((gy1 - gy0) * (0.1073 / max_y))
    draw.line([(gx0, sy), (gx1, sy)], fill=(40, 210, 125, 180), width=2)
    draw.text(
        (gx0 + 6, sy - 18),
        "0.107m swish tol",
        fill=(70, 230, 145, 220),
        font=_font(13, bold=False),
    )

    for g_val in (0.0, 2.0, 4.0):
        gy = gy1 - int((gy1 - gy0) * (g_val / max_y))
        draw.text(
            (x0 + 10, gy - 8),
            f"{g_val:.0f}m",
            fill=(140, 165, 190, 220),
            font=_font(13, bold=False),
        )

    # Draw all 16 curves dimmed up to max_it, bright up to active_iter
    for s_idx in range(total_spots):
        pts_all = []
        pts_now = []
        for r in history:
            it_r = r["iter"]
            err = min(max_y, float(r["rim_err_m"][s_idx]))
            px = gx0 + int((gx1 - gx0) * it_r / max_it)
            py = gy1 - int((gy1 - gy0) * err / max_y)
            pts_all.append((px, py))
            if it_r <= active_iter:
                pts_now.append((px, py))
        if len(pts_all) >= 2:
            draw.line(pts_all, fill=(75, 105, 145, 70), width=1)
        if len(pts_now) >= 2:
            # Color gradient from cyan to emerald across the 16 spots
            frac = s_idx / max(1, total_spots - 1)
            col = (
                int(45 + 65 * frac),
                int(205 + 35 * (1.0 - frac)),
                int(245 - 105 * frac),
                215,
            )
            draw.line(pts_now, fill=col, width=2)

    # Vertical cursor line at active_iter
    cx = gx0 + int((gx1 - gx0) * min(max_it, active_iter) / max_it)
    draw.line([(cx, gy0), (cx, gy1)], fill=(255, 200, 70, 230), width=2)
    return np.asarray(img.convert("RGB"))


def _draw_end_card(
    base_frame: np.ndarray,
    report: dict[str, Any],
    meta: dict[str, Any],
    alpha: float,
) -> np.ndarray:
    """Cinematic closing card with exact measured 16-spot stats."""
    dimmed = (base_frame.astype(np.float32) * (1.0 - 0.72 * alpha)).astype(np.uint8)
    img = Image.fromarray(dimmed).convert("RGBA")
    w, h = img.size
    a = int(255 * alpha)
    final_rep = report["level1"][-1]
    makes = final_rep["makes"]
    swishes = final_rep["swishes"]
    opt_s = meta["optimization_time_s"]
    rad_errs = [
        s["crossing_radial_error_m"]
        for s in final_rep["spots"]
        if s["crossing_radial_error_m"] is not None
    ]
    mean_dr_cm = 100.0 * (sum(rad_errs) / max(1, len(rad_errs)))
    dists = [float(s["distance_m"]) for s in final_rep["spots"]]
    min_d, max_d = min(dists), max(dists)
    is_v2 = meta.get("shot_style") == "overhead_jumpshot_v2"
    rolls = [
        float(s["waist_roll_span_deg"])
        for s in final_rep["spots"]
        if "waist_roll_span_deg" in s
    ]
    spins = [
        float(s["backspin_rad_s"]) for s in final_rep["spots"] if "backspin_rad_s" in s
    ]
    line4 = (
        f"Half-Court: {min_d:.2f}m–{max_d:.2f}m (-62°..+62°)  |  "
        f"Mean Waist Roll: {sum(rolls)/max(1, len(rolls)):.2f}°  |  "
        f"Backspin: +{sum(spins)/max(1, len(spins)):.1f} rad/s"
        if (is_v2 and rolls and spins)
        else f"Half-Court Coverage: {min_d:.2f} m – {max_d:.2f} m · -62° to +62°  |  Zero Scripted Ball Velocity"
    )
    line5 = (
        "GPU Analytic MuJoCo Adjoint (condim=4)  ·  12× DexUni Cable Net  ·  Zero-Firefly Offline RT"
        if is_v2
        else "Pure GPU Analytic MuJoCo Adjoint (condim=4, elliptic)  ·  Offline Path Tracing (OptiX + ACES)"
    )

    lines = [
        (
            "EMBODICHAIN  ×  DEXUNI ADJOINT",
            _font(28, bold=True),
            (85, 220, 255, a),
            h // 2 - 178,
        ),
        (
            f"{makes}/16 MAKES  ·  {swishes}/16 PURE SWISH",
            _font(54, bold=True),
            (50, 240, 155, a),
            h // 2 - 122,
        ),
        (
            f"Mean Rim Radial Error: {mean_dr_cm:.2f} cm   |   16 Spots Parallel Opt: {opt_s:.1f} s (1× RTX 5090)",
            _font(24, bold=False),
            (228, 240, 252, a),
            h // 2 - 26,
        ),
        (
            line4,
            _font(22, bold=False),
            (170, 206, 236, a),
            h // 2 + 28,
        ),
        (
            line5,
            _font(21, bold=True),
            (255, 190, 82, a),
            h // 2 + 118,
        ),
    ]
    measure = ImageDraw.Draw(img)
    max_lw = max(_text_width(measure, txt, fnt) for txt, fnt, _, _ in lines)
    half_cw = min(w // 2 - 48, max(620, max_lw // 2 + 64))
    _alpha_rect(
        img,
        (w // 2 - half_cw, h // 2 - 224, w // 2 + half_cw, h // 2 + 216),
        fill=(9, 14, 24, int(222 * alpha)),
        outline=(45, 220, 150, int(225 * alpha)),
        radius=22,
        width=3,
    )
    draw = ImageDraw.Draw(img)
    cx = w // 2
    for txt, fnt, col, y_pos in lines:
        tw = _text_width(draw, txt, fnt)
        draw.text((cx - tw // 2, y_pos), txt, fill=col, font=fnt)
    return np.asarray(img.convert("RGB"))


def _cross_dissolve(
    seg_a: list[np.ndarray], seg_b: list[np.ndarray], n_blend: int = 10
) -> list[np.ndarray]:
    if not seg_a or not seg_b or n_blend <= 0:
        return seg_a + seg_b
    k = min(n_blend, len(seg_a), len(seg_b))
    out = list(seg_a[:-k])
    for i in range(k):
        alpha = (i + 1) / (k + 1)
        blended = (
            (1.0 - alpha) * seg_a[-k + i].astype(np.float32)
            + alpha * seg_b[i].astype(np.float32)
        ).astype(np.uint8)
        out.append(blended)
    out.extend(seg_b[k:])
    return out


# ----------------------------------------------------------------------------
# Shared helpers for loading recorded Level-1 16-spot data
# ----------------------------------------------------------------------------


def _load_director_data(data_dir: Path) -> dict[str, Any]:
    rec = np.load(data_dir / "level1_16spots_recordings.npz", allow_pickle=False)
    meta = json.loads(
        (data_dir / "level1_16spots_meta.json").read_text(encoding="utf-8")
    )
    report = json.loads(
        (data_dir / "generalization_validation_report.json").read_text(encoding="utf-8")
    )
    if "spots" in meta and meta["spots"]:
        spots = tuple(DiffShotSpot(**s) for s in meta["spots"])
    else:
        spots = OVERHEAD_16_SPOTS
    return {
        "snapshot_iters": rec["snapshot_iters"].tolist(),
        "snapshot_rec_ball": rec["snapshot_rec_ball"],  # (S, T+1, 16, 7)
        "snapshot_rec_qpos": rec["snapshot_rec_qpos"],  # (S, T+1, 16, 29)
        "snapshot_score_step": rec["snapshot_score_step"],  # (S, 16)
        "robot_root_pose": rec["robot_root_pose"],  # (16, 7)
        "robot_joint_names": tuple(str(x) for x in rec["robot_joint_names"].tolist()),
        "spots": spots,
        "meta": meta,
        "report": report,
    }


def _build_showcase_sim(
    *,
    num_envs: int,
    width: int,
    height: int,
    renderer: str,
    spp: int,
    num_robots_per_env: int,
    num_balls_per_env: int,
    num_arc_pools: int = 0,
    beads_per_arc: int = 12,
    num_trail_beads: int = 0,
    cable_seg_half_lens: np.ndarray | None = None,
    spots: tuple[DiffShotSpot, ...] | None = None,
    hoop: HoopGeometryCfg | None = None,
    theme: str = "arena",
) -> tuple[SimulationManager, dict[str, Any]]:
    """Build a firefly-clean indoor basketball arena/studio for Offline Path Tracing."""
    hoop_cfg = hoop or HoopGeometryCfg()
    active_spots = spots or OVERHEAD_16_SPOTS
    g1_path, profile = resolve_unitree_g1_source()
    joint_names = tuple(profile["robot"]["joint_names"])
    drives = _shooting_drive_maps(joint_names, profile["robot"])
    textures = ensure_arena_textures()

    spot_xy = [
        (
            hoop_cfg.rim_center[0]
            - s.distance_m * math.cos(math.radians(s.azimuth_deg)),
            hoop_cfg.rim_center[1]
            + s.distance_m * math.sin(math.radians(s.azimuth_deg)),
        )
        for s in active_spots
    ]

    exposure = 1.05 if theme == "studio" else 0.92
    sim_cfg = SimulationManagerCfg(
        width=width,
        height=height,
        headless=True,
        device="cuda:0",
        num_envs=num_envs,
        arena_space=36.0 if num_envs > 1 else 20.0,
        enable_ground_plane=False,
        physics_cfg=NewtonPhysicsCfg(
            device="cuda:0",
            physics_dt=0.02,
            num_substeps=1,
            use_cuda_graph=False,
            sync_to_renderer=False,
            # Replay-only visual showcase: exact physical trajectories are loaded
            # from level1_16spots_recordings.npz (DexUni 50Hz / 4x5ms), so
            # semi_implicit avoids compiling a 464-DOF MuJoCo solver in 1 world.
            solver_cfg={"solver_type": "semi_implicit"},
        ),
        render_cfg=build_offline_rt_render_cfg(
            renderer=renderer, spp=spp, exposure=exposure
        ),
    )

    sim = SimulationManager(sim_cfg)
    try:
        add_enriched_arena_lighting(sim, theme=theme)
        add_enriched_arena_visuals(
            sim,
            hoop_cfg,
            spot_positions_xy=(
                spot_xy if (num_envs == 1 and theme != "studio") else None
            ),
            textures=textures,
            include_static_net=(cable_seg_half_lens is None),
            theme=theme,
        )

        # Optional 168-segment replay visual net driven by recorded DexUni CableObject poses
        net_segs: list[list[Any]] = []
        if cable_seg_half_lens is not None:
            mat_cotton = VisualMaterialCfg(
                uid="replay_cable_cotton_net",
                base_color=[0.95, 0.95, 0.93, 1.0],
                roughness=0.86,
                metallic=0.0,
            )
            n_loops, n_segs = cable_seg_half_lens.shape
            for k in range(n_loops):
                loop_objs = []
                for j in range(n_segs):
                    loop_objs.append(
                        sim.add_visual_object(
                            VisualObjectCfg(
                                uid=f"replay_net_l{k}_s{j}",
                                init_pos=(0.0, 0.0, -18.0),
                                shape=CylinderCfg(
                                    radius=0.0046,
                                    half_height=float(cable_seg_half_lens[k, j]),
                                    axis="Z",
                                    visual_material=mat_cotton,
                                ),
                            )
                        )
                    )
                net_segs.append(loop_objs)

        robots = []
        for k in range(num_robots_per_env):
            robots.append(
                sim.add_robot(
                    RobotCfg(
                        uid=f"g1_{k}",
                        fpath=g1_path,
                        build_pk_chain=False,
                        init_pos=(-2.5, 0.0, PELVIS_HEIGHT_M),
                        control_parts={"locomotion": list(joint_names)},
                        asset_physics_mode="overlay",
                        root_props=ArticulationRootPropertiesCfg(
                            fixed_base=True, self_collision_enabled=False
                        ),
                        joint_drive_props=JointDrivePropertiesCfg(
                            drive_type="force", target_mode="position", **drives
                        ),
                    )
                )
            )

        mat_ball = build_basketball_material(
            uid="hero_basketball_mat", textures=textures
        )
        balls = []
        for k in range(num_balls_per_env):
            balls.append(
                sim.add_visual_object(
                    VisualObjectCfg(
                        uid=f"vis_ball_{k}",
                        init_pos=(0.0, 0.0, -15.0),
                        shape=SphereCfg(
                            radius=hoop_cfg.ball_radius,
                            resolution=40,
                            visual_material=mat_ball,
                        ),
                    )
                )
            )

        # Low-variance luminous 3D trajectory arc pools (tamed emissive prevents RT fireflies!)
        arc_palette = [
            ("arc_red", [1.0, 0.24, 0.18, 1.0], [1.0, 0.20, 0.14], 0.95),
            ("arc_amber", [1.0, 0.68, 0.18, 1.0], [1.0, 0.62, 0.12], 1.00),
            ("arc_cyan", [0.18, 0.86, 1.0, 1.0], [0.14, 0.82, 1.0], 1.05),
            ("arc_emerald", [0.18, 0.96, 0.58, 1.0], [0.14, 0.95, 0.54], 1.25),
        ]
        arc_pools: list[list[Any]] = []
        for p_idx in range(num_arc_pools):
            mat_name, bc, em, ei = arc_palette[p_idx % len(arc_palette)]
            mat_arc = VisualMaterialCfg(
                uid=f"{mat_name}_{p_idx}",
                base_color=bc,
                emissive=em,
                emissive_intensity=ei,
                roughness=0.28,
            )
            pool_objs = []
            rad = 0.022 if p_idx < num_arc_pools - 1 else 0.026
            for b_idx in range(16 * beads_per_arc):
                pool_objs.append(
                    sim.add_visual_object(
                        VisualObjectCfg(
                            uid=f"arc_p{p_idx}_b{b_idx}",
                            init_pos=(0.0, 0.0, -18.0),
                            shape=SphereCfg(
                                radius=rad, resolution=12, visual_material=mat_arc
                            ),
                        )
                    )
                )
            arc_pools.append(pool_objs)

        trail_beads = []
        if num_trail_beads > 0:
            mat_trail = VisualMaterialCfg(
                uid="hero_ball_trail_glow",
                base_color=[1.0, 0.68, 0.26, 1.0],
                emissive=[1.0, 0.56, 0.18],
                emissive_intensity=1.15,
                roughness=0.25,
            )
            for k in range(num_trail_beads):
                rad = 0.008 + 0.012 * (1.0 - k / max(1, num_trail_beads - 1))
                trail_beads.append(
                    sim.add_visual_object(
                        VisualObjectCfg(
                            uid=f"trail_bead_{k}",
                            init_pos=(0.0, 0.0, -18.0),
                            shape=SphereCfg(
                                radius=rad, resolution=12, visual_material=mat_trail
                            ),
                        )
                    )
                )

        fx = width * 0.72
        cam = sim.add_sensor(
            CameraCfg(
                uid="director_cam",
                width=width,
                height=height,
                near=0.05,
                far=60.0,
                intrinsics=(fx, fx, width * 0.5, height * 0.5),
                enable_color=True,
                enable_depth=False,
                extrinsics=CameraCfg.ExtrinsicsCfg(
                    eye=(-5.2, -4.6, 2.8), target=(-0.6, 0.0, 1.9), up=(0.0, 0.0, 1.0)
                ),
            )
        )

        sim.prepare()
        handles = {
            "robots": robots,
            "balls": balls,
            "arc_pools": arc_pools,
            "trail_beads": trail_beads,
            "net_segs": net_segs,
            "cam": cam,
            "director": DirectorCamera(cam, width, height),
        }
        return sim, handles
    except Exception:
        sim.close()
        raise


def _format_hero_overlay_metrics(hero_info: dict[str, Any]) -> tuple[str, str]:
    """Format hero crossing radial error and entry angle without fabricated fallbacks."""
    raw_dr = hero_info.get("crossing_radial_error_m")
    raw_ent = hero_info.get("entry_angle_deg")
    dr_txt = f"{float(raw_dr) * 100.0:.2f} cm" if raw_dr is not None else "N/A"
    ent_txt = f"{float(raw_ent):.1f}°" if raw_ent is not None else "N/A"
    return dr_txt, ent_txt


def _pick_hero_spot(report: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Select the cleanest front-court mid-range SWISH spot for Act 3 Hero Bullet-Time."""
    final_spots = report["level1"][-1]["spots"]

    def _dr_key(idx: int) -> float:
        dr = final_spots[idx].get("crossing_radial_error_m")
        return float(dr) if dr is not None else float("inf")

    def _miss_key(idx: int) -> float:
        d = final_spots[idx].get("min_rim_dist_m")
        return float(d) if d is not None else float("inf")

    # Prefer front-court spots (|az| <= 35 deg) so the Act 3A -> 3B -> 3C right-side
    # camera dolly stays strictly on the court side without crossing behind the baseline.
    preferred = [
        i
        for i, s in enumerate(final_spots)
        if s.get("shot_type") == "SWISH"
        and 2.1 <= float(s["distance_m"]) <= 3.3
        and abs(float(s["azimuth_deg"])) <= 35.0
    ]
    mid_swish = preferred or [
        i
        for i, s in enumerate(final_spots)
        if s.get("shot_type") == "SWISH" and 2.1 <= float(s["distance_m"]) <= 3.3
    ]
    any_swish = mid_swish or [
        i for i, s in enumerate(final_spots) if s.get("shot_type") == "SWISH"
    ]
    if any_swish:
        hero_i = min(any_swish, key=_dr_key)
        return hero_i, final_spots[hero_i]

    any_make = [i for i, s in enumerate(final_spots) if bool(s.get("scored"))]
    if any_make:
        hero_i = min(any_make, key=_dr_key)
        return hero_i, final_spots[hero_i]

    hero_i = min(range(len(final_spots)), key=_miss_key)
    return hero_i, final_spots[hero_i]


def _select_progression_snaps(report_l1: list[dict[str, Any]]) -> list[int]:
    """Choose 4 monotonically climbing snapshot indices (Iter 0 -> two rising mid-iters -> final)."""
    n = len(report_l1)
    if n <= 4:
        return list(range(n))
    # Pick intermediate snapshots that actually show makes rising (e.g. 0 -> 8 -> 14 -> 16)
    positive_mids = [
        i for i in range(1, n - 1) if int(report_l1[i].get("makes", 0)) > 0
    ]
    if len(positive_mids) >= 2:
        chosen = [0, positive_mids[0], positive_mids[-1], n - 1]
    elif len(positive_mids) == 1:
        mid0 = max(1, positive_mids[0] - 1)
        chosen = [0, mid0, positive_mids[0], n - 1]
    else:
        chosen = [0, 1, n - 2, n - 1]
    return list(dict.fromkeys(chosen))


def _wave_start_delays_s(
    spots: tuple[DiffShotSpot, ...] = OVERHEAD_16_SPOTS,
) -> dict[int, float]:
    """Consistent left-to-right stadium wave launch delays (+0.13s stagger)."""
    wave_order = sorted(
        range(len(spots)),
        key=lambda idx: (
            -spots[idx].azimuth_deg,
            spots[idx].distance_m,
        ),
    )
    return {spot_idx: rank * 0.13 for rank, spot_idx in enumerate(wave_order)}


def simulate_wave_cable_net(
    data_dir: Path,
    output_dir: Path,
    *,
    n4_live: int = 240,
) -> Path:
    """Headless DexUni pre-sim recording 12-loop CableObject deformation for Act 4's 16-ball wave."""
    output_dir.mkdir(parents=True, exist_ok=True)
    data = _load_director_data(data_dir)
    snap_ball = data["snapshot_rec_ball"][-1]  # (91, 16, 7)
    snap_score = data["snapshot_score_step"][-1]  # (16,)
    start_delays_s = _wave_start_delays_s(data["spots"])
    hoop = HoopGeometryCfg()

    t0 = time.perf_counter()
    dt_outer = 1.0 / 120.0
    with SimulationManager(
        SimulationManagerCfg(
            width=128,
            height=128,
            headless=True,
            device="cuda:0",
            num_envs=1,
            arena_space=20.0,
            enable_ground_plane=False,
            physics_cfg=NewtonPhysicsCfg(
                device="cuda:0",
                physics_dt=dt_outer,
                num_substeps=4,
                use_cuda_graph=False,
                sync_to_renderer=False,
                collision_cfg=None,
                solver_cfg={
                    "solver_type": "dexuni",
                    "vbd_options": {
                        "iterations": 16,
                        "rigid_contact_history": True,
                        "friction_epsilon": 0.002,
                    },
                    "collision_options": {"contact_matching": "latest"},
                },
            ),
            render_cfg=RenderCfg(renderer="no-render"),
        )
    ) as sim:
        phys_hoop = HoopGeometryCfg(rim_tube_radius=hoop.rim_tube_radius * 0.85)
        sim.add_rigid_object(build_hoop_rim_cfg(DiffShotSceneCfg(hoop=phys_hoop)))

        ball_attrs = RigidBodyPhysicsCfg(
            mass_props=MassPropertiesCfg(mass=hoop.ball_mass),
            collision_props=NewtonCollisionPropertiesCfg(margin=0.001, gap=0.002),
            material_props=NewtonRigidBodyMaterialCfg(
                dynamic_friction=0.45, ke=2.5e4, kd=200.0
            ),
        )
        phys_balls = []
        for i in range(16):
            phys_balls.append(
                sim.add_rigid_object(
                    RigidObjectCfg(
                        uid=f"wave_ball_{i}",
                        body_type="dynamic",
                        init_pos=(-5.0 - 0.5 * i, 0.0, 4.0),
                        shape=SphereCfg(radius=hoop.ball_radius, resolution=16),
                        attrs=ball_attrs,
                    )
                )
            )
        cables = add_deformable_cable_net(sim, hoop)
        sim.prepare()

        dev = torch.device(sim.device)
        zero_v3 = torch.zeros((1, 3), dtype=torch.float32, device=dev)
        park_poses = [
            torch.tensor(
                [[-5.0 - 0.5 * i, 0.0, 4.0, 0.0, 0.0, 0.0, 1.0]],
                dtype=torch.float32,
                device=dev,
            )
            for i in range(16)
        ]

        # Settle the 12 CableObject loops into gravitational hyperboloid equilibrium (0.60 s)
        for _ in range(72):
            for i in range(16):
                phys_balls[i].set_local_pose(park_poses[i])
                phys_balls[i].set_velocity(zero_v3, zero_v3)
            sim.update(step=1, render_final_step=False)

        rest_poses = (
            torch.stack([c.data.segment_pose_w[0] for c in cables], dim=0)
            .cpu()
            .numpy()
            .astype(np.float32)
        )  # (12, 14, 7)
        # Compute accurate half-lengths from consecutive segment COM spacing (+12% overlap)
        n_loops, n_segs, _ = rest_poses.shape
        seg_half_lens = np.full((n_loops, n_segs), 0.036, dtype=np.float32)
        for k in range(n_loops):
            pts_c = rest_poses[k, :, :3]
            for j in range(n_segs):
                if j == 0:
                    d_len = float(np.linalg.norm(pts_c[1] - pts_c[0]))
                elif j == n_segs - 1:
                    d_len = float(np.linalg.norm(pts_c[-1] - pts_c[-2]))
                else:
                    d_len = 0.5 * (
                        float(np.linalg.norm(pts_c[j] - pts_c[j - 1]))
                        + float(np.linalg.norm(pts_c[j + 1] - pts_c[j]))
                    )
                seg_half_lens[k, j] = max(0.015, 0.56 * d_len)

        # Prepare per-ball launch triggers right above the rim during Act 4's 16-ball wave
        launched = [False] * 16
        parked_after = [False] * 16
        launch_info: list[tuple[float, np.ndarray, np.ndarray]] = []
        for i in range(16):
            sc_i = int(snap_score[i]) if snap_score[i] > 0 else 56
            t_src = max(14, sc_i - 10)
            t_trigger = start_delays_s[i] + t_src * 0.02
            p_src = snap_ball[t_src, i].astype(np.float32)
            v_src = (
                (snap_ball[t_src + 1, i, :3] - snap_ball[t_src - 1, i, :3]) / 0.04
            ).astype(np.float32)
            launch_info.append((t_trigger, p_src, v_src))

        wave_poses = np.zeros((n4_live, n_loops, n_segs, 7), dtype=np.float32)
        max_disp = 0.0
        for f in range(n4_live):
            wave_poses[f] = (
                torch.stack([c.data.segment_pose_w[0] for c in cables], dim=0)
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            disp_f = float(
                np.linalg.norm(
                    wave_poses[f, :, :, :3] - rest_poses[:, :, :3], axis=-1
                ).max()
            )
            max_disp = max(max_disp, disp_f)

            # Advance 4 steps @ 120 Hz (= 1 video frame @ 30 fps)
            for sub in range(4):
                t_sim = (f * 4 + sub) * dt_outer
                for i in range(16):
                    t_trig, p_src, v_src = launch_info[i]
                    if not launched[i]:
                        if t_sim >= t_trig:
                            launched[i] = True
                            phys_balls[i].set_local_pose(_pose7_to_tensor(p_src, dev))
                            phys_balls[i].set_velocity(
                                torch.tensor(
                                    [v_src.tolist()], dtype=torch.float32, device=dev
                                ),
                                torch.tensor(
                                    [[0.0, -7.0, 0.0]], dtype=torch.float32, device=dev
                                ),
                            )
                        else:
                            phys_balls[i].set_local_pose(park_poses[i])
                            phys_balls[i].set_velocity(zero_v3, zero_v3)
                    elif not parked_after[i]:
                        bz = float(phys_balls[i].get_local_pose()[0, 2].item())
                        if bz < 2.15:
                            parked_after[i] = True
                            phys_balls[i].set_local_pose(park_poses[i])
                            phys_balls[i].set_velocity(zero_v3, zero_v3)
                    else:
                        phys_balls[i].set_local_pose(park_poses[i])
                        phys_balls[i].set_velocity(zero_v3, zero_v3)
                sim.update(step=1, render_final_step=False)

    out_npz = output_dir / "wave_cable_net.npz"
    np.savez_compressed(
        out_npz,
        rest_poses=rest_poses,
        wave_poses=wave_poses,
        seg_half_lens=seg_half_lens,
    )
    print(
        f"[CABLE SIM DONE] 16-ball wave net recorded ({n4_live} frames, max_disp={max_disp*100:.1f} cm) "
        f"in {time.perf_counter()-t0:.1f}s -> {out_npz}",
        flush=True,
    )
    return out_npz


def render_bullettime_cable_act(
    data_dir: Path,
    output_dir: Path,
    *,
    renderer: str = "rt",
    spp: int = 16,
    width: int = 1920,
    height: int = 1080,
    theme: str = "arena",
) -> Path:
    """Render Act 3C (0.22x Bullet-Time Rim Orbit) with LIVE DexUni CableObject tube net."""
    import imageio.v2 as imageio

    output_dir.mkdir(parents=True, exist_ok=True)
    data = _load_director_data(data_dir)
    snap_ball = data["snapshot_rec_ball"][-1]  # (91, 16, 7)
    snap_score = data["snapshot_score_step"][-1]
    hero_i, hero_info = _pick_hero_spot(data["report"])
    hero_sc = int(snap_score[hero_i]) if snap_score[hero_i] > 0 else 54
    rb_h = snap_ball[:, hero_i]  # (91, 7)

    t_start = max(16, hero_sc - 12)
    p0 = rb_h[t_start, :3].astype(np.float64)
    q0 = rb_h[t_start, 3:7].astype(np.float32)
    v0 = ((rb_h[t_start + 1, :3] - rb_h[t_start - 1, :3]) / 0.04).astype(np.float64)

    hoop = HoopGeometryCfg()
    textures = ensure_arena_textures()
    spot_xy = [
        (
            hoop.rim_center[0] - s.distance_m * math.cos(math.radians(s.azimuth_deg)),
            hoop.rim_center[1] + s.distance_m * math.sin(math.radians(s.azimuth_deg)),
        )
        for s in data["spots"]
    ]

    t0 = time.perf_counter()
    dt_outer = 1.0 / 240.0
    act3c_frames: list[np.ndarray] = []
    max_disp = 0.0
    with SimulationManager(
        SimulationManagerCfg(
            width=width,
            height=height,
            headless=True,
            device="cuda:0",
            num_envs=1,
            arena_space=20.0,
            enable_ground_plane=False,
            physics_cfg=NewtonPhysicsCfg(
                device="cuda:0",
                physics_dt=dt_outer,
                num_substeps=2,
                use_cuda_graph=False,
                sync_to_renderer=False,
                collision_cfg=None,
                solver_cfg={
                    "solver_type": "dexuni",
                    "vbd_options": {
                        "iterations": 16,
                        "rigid_contact_history": True,
                        "friction_epsilon": 0.002,
                    },
                    "collision_options": {"contact_matching": "latest"},
                },
            ),
            render_cfg=build_offline_rt_render_cfg(
                renderer=renderer,
                spp=spp,
                exposure=1.05 if theme == "studio" else 0.92,
            ),
        )
    ) as sim:
        add_enriched_arena_lighting(sim, theme=theme)
        add_enriched_arena_visuals(
            sim,
            hoop,
            spot_positions_xy=spot_xy if theme != "studio" else None,
            textures=textures,
            include_static_net=False,
            theme=theme,
        )

        phys_hoop = HoopGeometryCfg(rim_tube_radius=hoop.rim_tube_radius * 0.85)
        sim.add_rigid_object(build_hoop_rim_cfg(DiffShotSceneCfg(hoop=phys_hoop)))
        mat_ball = build_basketball_material(uid="hero_bt_ball_mat", textures=textures)
        ball = sim.add_rigid_object(
            RigidObjectCfg(
                uid="hero_basketball",
                body_type="dynamic",
                init_pos=tuple(p0.tolist()),
                shape=SphereCfg(
                    radius=hoop.ball_radius, resolution=40, visual_material=mat_ball
                ),
                attrs=RigidBodyPhysicsCfg(
                    mass_props=MassPropertiesCfg(mass=hoop.ball_mass),
                    collision_props=NewtonCollisionPropertiesCfg(
                        margin=0.001, gap=0.002
                    ),
                    material_props=NewtonRigidBodyMaterialCfg(
                        dynamic_friction=0.45, ke=2.5e4, kd=200.0
                    ),
                ),
            )
        )
        rim_sensor = sim.add_sensor(
            ContactSensorCfg(
                uid="bt_ball_rim_contact",
                rigid_uid_list=["hero_basketball", "hoop_rim"],
                filter_need_both_actor=True,
                max_contacts_per_env=32,
            )
        )
        cables = add_deformable_cable_net(sim, hoop)

        # Delicate low-variance golden motion trail behind the soaring basketball
        num_trail_beads = 14
        mat_trail = VisualMaterialCfg(
            uid="hero_bt_trail_glow",
            base_color=[1.0, 0.68, 0.26, 1.0],
            emissive=[1.0, 0.56, 0.18],
            emissive_intensity=1.10,
            roughness=0.25,
        )
        trail_beads = [
            sim.add_visual_object(
                VisualObjectCfg(
                    uid=f"bt_trail_{k}",
                    init_pos=(0.0, 0.0, -18.0),
                    shape=SphereCfg(
                        radius=0.008 + 0.011 * (1.0 - k / max(1, num_trail_beads - 1)),
                        resolution=12,
                        visual_material=mat_trail,
                    ),
                )
            )
            for k in range(num_trail_beads)
        ]

        fx = width * 0.72
        cam = sim.add_sensor(
            CameraCfg(
                uid="director_cam",
                width=width,
                height=height,
                near=0.05,
                far=60.0,
                intrinsics=(fx, fx, width * 0.5, height * 0.5),
                enable_color=True,
                enable_depth=False,
                extrinsics=CameraCfg.ExtrinsicsCfg(
                    eye=(-1.25, -1.28, 3.20),
                    target=(0.04, 0.0, 2.94),
                    up=(0.0, 0.0, 1.0),
                ),
            )
        )

        sim.prepare()
        dev = torch.device(sim.device)
        dcam = DirectorCamera(cam, width, height)
        bt_tracker = ShotScoreTracker(num_envs=1, hoop=hoop, device=dev)
        zero_v3 = torch.zeros((1, 3), dtype=torch.float32, device=dev)
        park_pose = torch.tensor(
            [[-4.0, 0.0, 4.0, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=dev
        )

        # 1. Settle 12 CableObject cotton loops into authentic NBA hyperboloid waist (0.60 s)
        for _ in range(144):
            ball.set_local_pose(park_pose)
            ball.set_velocity(zero_v3, zero_v3)
            sim.update(step=1, render_final_step=False)

        rest_pos = torch.stack([c.data.segment_pos_w[0] for c in cables], dim=0).clone()

        # 2. Launch dynamic basketball on recorded hero trajectory
        ball.set_local_pose(
            torch.tensor(
                [[p0[0], p0[1], p0[2], q0[0], q0[1], q0[2], q0[3]]],
                dtype=torch.float32,
                device=dev,
            )
        )
        ball.set_velocity(
            torch.tensor([[v0[0], v0[1], v0[2]]], dtype=torch.float32, device=dev),
            torch.tensor([[0.0, -8.0, 0.0]], dtype=torch.float32, device=dev),
        )
        bt_tracker.reset()

        # Pre-seed history from recorded arc leading up to t_start so trail extends cleanly
        ball_hist: list[np.ndarray] = [
            _interp_ball_pose(rb_h, t_start - 0.5 * (24 - j)) for j in range(24)
        ]

        def _step_and_track() -> np.ndarray:
            sim.update(step=1, render_final_step=False)
            b_pose = ball.get_local_pose()
            bp = b_pose[:, :3]
            bv = ball.body_data.lin_vel
            rim_sensor.update()
            r_hit = rim_sensor.get_data()["is_valid"].to(device=dev).any(dim=-1)
            bt_tracker.update(bp, bv, rim_contact=r_hit)
            pose_np = b_pose[0].cpu().numpy().astype(np.float32)
            ball_hist.append(pose_np)
            return pose_np

        # Advance 26 steps (0.108 s) to match Act 3B handoff right before rim entry
        for _ in range(26):
            _step_and_track()

        # Warm up 1 Offline RT frame
        dcam.aim((-1.25, -1.28, 3.22), (0.04, 0.0, 2.96), fov_x_deg=44.0)
        _ = _capture_rgb(sim, cam)

        # 3. Render 115 silky bullet-time frames (~0.18x–0.22x real-time) orbiting the rim & live net!
        n3c = 115
        still_saved = False
        dr_txt, ent_txt = _format_hero_overlay_metrics(hero_info)
        hero_shot_type = str(hero_info.get("shot_type", "MISS"))
        hero_is_swish = hero_shot_type == "SWISH"
        clear_z_m = hoop.rim_center[2] - hoop.ball_radius - hoop.rim_tube_radius

        for f in range(n3c):
            p = f / max(1, n3c - 1)
            # Slow down to 1 step (4.17ms) during rim entry & peak net stretch, 2 steps during rebound
            n_phys_steps = 1 if f < 82 else 2
            for _ in range(n_phys_steps):
                _step_and_track()

            b_now = ball_hist[-1]
            bt_scored = bool(bt_tracker.scored[0].item())
            bt_type = int(bt_tracker.shot_type[0].item())
            bt_touched_rim = bool(bt_tracker.touched_rim[0].item())

            if bt_scored:
                if bt_type == SHOT_TYPE_SWISH and hero_is_swish:
                    badge_txt, badge_rgb = "SWISH!", (45, 240, 150)
                elif bt_type == SHOT_TYPE_BANK or hero_shot_type == "BANK":
                    badge_txt, badge_rgb = "BANK SHOT", (255, 205, 75)
                elif bt_type == SHOT_TYPE_RIM_IN or bt_touched_rim:
                    badge_txt, badge_rgb = "RIM-IN", (255, 205, 75)
                else:
                    badge_txt, badge_rgb = hero_shot_type, (255, 205, 75)
            elif b_now[2] <= clear_z_m:
                badge_txt, badge_rgb = "MISS", (245, 92, 86)
            else:
                badge_txt, badge_rgb = "0.22× BULLET TIME", (255, 110, 90)

            contact_status = (
                "zero rim/board touch"
                if (hero_is_swish and not bt_touched_rim)
                else (
                    "rim contact detected"
                    if bt_touched_rim
                    else f"outcome: {hero_shot_type}"
                )
            )

            cur_pos = torch.stack([c.data.segment_pos_w[0] for c in cables], dim=0)
            disp = float(torch.linalg.norm(cur_pos - rest_pos, dim=-1).max().item())
            max_disp = max(max_disp, disp)

            # Place subtle golden trail beads behind ball, keeping >= 0.19 m clear of ball & net
            for k, bead in enumerate(trail_beads):
                h_idx = len(ball_hist) - 1 - (k + 1) * 4
                if h_idx >= 0:
                    p_bead = ball_hist[h_idx]
                    if (
                        p_bead[2] > hoop.rim_center[2] + 0.06
                        and float(np.linalg.norm(p_bead[:3] - b_now[:3])) >= 0.19
                    ):
                        bead.set_local_pose(_pose7_to_tensor(p_bead, dev))
                    else:
                        bead.set_local_pose(_hide_pose(dev))
                else:
                    bead.set_local_pose(_hide_pose(dev))

            # 90-degree unobstructed front-court bullet-time orbit (-125 deg -> -215 deg):
            # stays strictly on court side (x in [-1.48, -0.95]) so the glass backboard frames behind!
            ang_orb = math.radians(-125.0 - 90.0 * _smootherstep(p))
            r_rim = 1.62 - 0.14 * math.sin(math.pi * p)
            eye = np.array(
                [
                    0.0 + r_rim * math.cos(ang_orb),
                    0.0 + r_rim * math.sin(ang_orb),
                    3.24 - 0.28 * _smootherstep(p),
                ]
            )
            tgt = np.array(
                [0.04, 0.0, 2.96 - 0.16 * _smootherstep(p)], dtype=np.float32
            )
            dcam.aim(eye, tgt, fov_x_deg=44.0)
            fr = _capture_rgb(sim, cam)[0]

            fr = _draw_top_pill(
                fr,
                (
                    "ACT III · 0.22× BULLET-TIME SWISH & DEFORMABLE CABLE NET"
                    if hero_is_swish
                    else "ACT III · 0.22× BULLET-TIME REPLAY & DEFORMABLE CABLE NET"
                ),
                f"12× DexUni CableObject net · radial error {dr_txt} · entry {ent_txt} · {contact_status}",
                badge=badge_txt,
                badge_rgb=badge_rgb,
            )
            act3c_frames.append(fr)

            # Save hero still right as ball stretches and billows the white cotton net!
            if not still_saved and b_now[2] <= 2.66 and disp >= 0.14:
                Image.fromarray(fr).save(output_dir / "still_04_bullettime_swish.png")
                still_saved = True

        if not still_saved and act3c_frames:
            Image.fromarray(act3c_frames[len(act3c_frames) // 2]).save(
                output_dir / "still_04_bullettime_swish.png"
            )

    p3c = output_dir / "seg_act3c_bullettime_cable.mp4"
    with imageio.get_writer(
        p3c,
        fps=30,
        codec="libx264",
        quality=9,
        macro_block_size=None,
        ffmpeg_params=["-pix_fmt", "yuv420p"],
    ) as w:
        for fr in act3c_frames:
            w.append_data(fr)
    print(
        f"[ACT 3C CABLE DONE] {len(act3c_frames)} frames (max_net_disp={max_disp*100:.1f} cm) "
        f"in {time.perf_counter()-t0:.1f}s -> {p3c}",
        flush=True,
    )
    return p3c


def _capture_rgb(sim: SimulationManager, cam: Any) -> np.ndarray:
    sim.sync_render_state()
    with sim.render_frame():
        sim.render_camera_group([cam.group_id])
        cam.update(fetch_only=True)
    return cam.get_data()["color"][..., :3].cpu().numpy()


def _pose7_to_tensor(pose7: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.as_tensor(pose7, dtype=torch.float32, device=device)
    return t.unsqueeze(0) if t.ndim == 1 else t


def _hide_pose(device: torch.device) -> torch.Tensor:
    return torch.tensor(
        [[0.0, 0.0, -18.0, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=device
    )


# ----------------------------------------------------------------------------
# PASS 0: Fast Look-Dev Stills (4 Full-HD Offline RT Stills in ~15 seconds!)
# ----------------------------------------------------------------------------


def render_lookdev_stills(
    data_dir: Path,
    output_dir: Path,
    *,
    renderer: str = "rt",
    spp: int = 24,
    width: int = 1920,
    height: int = 1080,
    theme: str = "arena",
) -> None:
    """Render 4 Full-HD offline RT look-dev stills to verify materials, lighting & framing."""
    output_dir.mkdir(parents=True, exist_ok=True)
    data = _load_director_data(data_dir)
    spots = data["spots"]
    is_v2 = data["meta"].get("shot_style") == "overhead_jumpshot_v2"
    rec_ball_final = data["snapshot_rec_ball"][-1]  # (T+1, 16, 7)
    rec_qpos_final = data["snapshot_rec_qpos"][-1]  # (T+1, 16, 29)
    root_poses = data["robot_root_pose"]  # (16, 7)
    score_steps = data["snapshot_score_step"][-1]

    sim, h = _build_showcase_sim(
        num_envs=1,
        width=width,
        height=height,
        renderer=renderer,
        spp=spp,
        num_robots_per_env=16,
        num_balls_per_env=16,
        num_arc_pools=4,
        beads_per_arc=12,
        spots=spots,
        theme=theme,
    )
    with sim:
        dev = torch.device(sim.device)
        dcam: DirectorCamera = h["director"]
        cam = h["cam"]

        # Place all 16 G1s around the half-court at release pose + 16 balls in flight
        for i in range(16):
            h["robots"][i].set_state(
                env_ids=[0],
                root_pose=_pose7_to_tensor(root_poses[i], dev),
                qpos=_pose7_to_tensor(rec_qpos_final[14, i], dev),
                clear_dynamics=True,
            )
            h["balls"][i].set_local_pose(_pose7_to_tensor(rec_ball_final[36, i], dev))

        # Populate red Iter-0 arcs + emerald Iter-134 dome arcs (using pool 3 = emerald!)
        for pool_idx, s_idx in ((0, 0), (3, -1)):
            pool = h["arc_pools"][pool_idx]
            rb = data["snapshot_rec_ball"][s_idx]
            for i in range(16):
                for b in range(12):
                    stp = int(12 + b * 4.2)
                    p = rb[stp, i, :3]
                    if p[2] < 0.35 or p[0] > 0.55:
                        pool[i * 12 + b].set_local_pose(_hide_pose(dev))
                    else:
                        p7 = np.array([p[0], p[1], p[2], 0, 0, 0, 1], dtype=np.float32)
                        pool[i * 12 + b].set_local_pose(_pose7_to_tensor(p7, dev))

        # Warm up 1 frame
        dcam.aim((-6.4, -4.6, 3.6), (-0.8, 0.0, 1.8), fov_x_deg=66.0)
        _ = _capture_rgb(sim, cam)

        # Still 1: 16-Robot Half-Court + Red-vs-Emerald Dome Overview
        dcam.aim((-6.4, -4.6, 3.6), (-0.8, 0.0, 1.8), fov_x_deg=66.0)
        img1 = _capture_rgb(sim, cam)[0]
        Image.fromarray(img1).save(output_dir / "lookdev_01_arena_dome.png")

        # Hide other 15 robots + arcs for clean hero closeups matching Act 3A hero spot
        hero_i, _ = _pick_hero_spot(data["report"])
        for p in h["arc_pools"]:
            for obj in p:
                obj.set_local_pose(_hide_pose(dev))
        for i in range(16):
            if i != hero_i:
                h["robots"][i].set_state(
                    env_ids=[0], root_pose=_hide_pose(dev), clear_dynamics=True
                )
                h["balls"][i].set_local_pose(_hide_pose(dev))

        # Still 2: Overhead jump-shot form closeup (exact Act 3A right-side 3/4 framing)
        rel_step = 5 if is_v2 else 8
        h["robots"][hero_i].set_state(
            env_ids=[0],
            root_pose=_pose7_to_tensor(root_poses[hero_i], dev),
            qpos=_pose7_to_tensor(rec_qpos_final[rel_step, hero_i], dev),
            clear_dynamics=True,
        )
        h["balls"][hero_i].set_local_pose(
            _pose7_to_tensor(rec_ball_final[rel_step, hero_i], dev)
        )
        rp = root_poses[hero_i, :3]
        bp_h = rec_ball_final[rel_step, hero_i, :3]
        if is_v2:
            az_h = math.atan2(-rp[1], -rp[0])
            fwd_h = np.array([math.cos(az_h), math.sin(az_h), 0.0], dtype=np.float32)
            right_h = np.array([math.sin(az_h), -math.cos(az_h), 0.0], dtype=np.float32)
            s_orb = _smootherstep(34.0 / 94.0)
            eye_v2 = (
                np.array([rp[0], rp[1], 1.48 + 0.24 * s_orb], dtype=np.float32)
                + right_h * (1.92 + 0.26 * s_orb)
                + fwd_h * (0.85 - 0.78 * s_orb)
            )
            tgt_base = (
                np.array([rp[0], rp[1], 1.40 + 0.24 * s_orb], dtype=np.float32)
                + fwd_h * 0.22
            )
            tgt_v2 = _lerp(
                tgt_base,
                np.minimum(bp_h, np.array([10.0, 10.0, 2.05], dtype=np.float32)),
                0.28 * (1.0 - s_orb),
            )
            dcam.aim(eye_v2, tgt_v2, fov_x_deg=52.0)
        else:
            dcam.aim(
                (rp[0] + 1.25, rp[1] - 1.55, 1.10),
                (0.5 * (rp[0] + bp_h[0]), bp_h[1], 1.02),
                fov_x_deg=54.0,
            )
        img2 = _capture_rgb(sim, cam)[0]
        Image.fromarray(img2).save(output_dir / "lookdev_02_hand_release.png")

        # Still 3: Tempered-glass backboard & pebbled basketball swish bullet-time closeup
        sc_stp = int(score_steps[hero_i]) if score_steps[hero_i] > 0 else 56
        h["balls"][hero_i].set_local_pose(
            _pose7_to_tensor(rec_ball_final[sc_stp, hero_i], dev)
        )
        dcam.aim((-1.25, -1.35, 3.25), (0.06, 0.0, 3.06), fov_x_deg=44.0)
        img3 = _capture_rgb(sim, cam)[0]
        Image.fromarray(img3).save(output_dir / "lookdev_03_glass_rim_swish.png")

    print(
        f"[LOOKDEV DONE] Saved 3 Full-HD offline RT stills in {output_dir}", flush=True
    )


# ----------------------------------------------------------------------------
# PASS 1: Act 1 — 4x4 (16-Arena) GPU Parallel Convergence Wall (Offline RT)
# ----------------------------------------------------------------------------


def render_wall_act(
    data_dir: Path,
    output_dir: Path,
    *,
    renderer: str = "rt",
    spp: int = 12,
    width: int = 1920,
    height: int = 1080,
    theme: str = "arena",
) -> Path:
    """Render Act 1: 16 parallel arenas evolving together across optimization snapshots."""
    import imageio.v2 as imageio

    output_dir.mkdir(parents=True, exist_ok=True)
    data = _load_director_data(data_dir)
    spots = data["spots"]
    snap_iters = data["snapshot_iters"]
    snap_ball = data["snapshot_rec_ball"]  # (S, T+1, 16, 7)
    snap_qpos = data["snapshot_rec_qpos"]  # (S, T+1, 16, 29)
    snap_score = data["snapshot_score_step"]  # (S, 16)
    root_poses = data["robot_root_pose"]  # (16, 7)
    history = data["meta"]["history"]
    report_l1 = data["report"]["level1"]
    min_d = min(s.distance_m for s in spots)
    max_d = max(s.distance_m for s in spots)

    tile_w, tile_h = width // 4, height // 4
    t0 = time.perf_counter()
    sim, h = _build_showcase_sim(
        num_envs=16,
        width=tile_w,
        height=tile_h,
        renderer=renderer,
        spp=spp,
        num_robots_per_env=1,
        num_balls_per_env=1,
        spots=spots,
        theme=theme,
    )

    frames: list[np.ndarray] = []
    # Pick 4 monotonically climbing evolution snapshots (e.g. 0/16 -> 8/16 -> 14/16 -> 16/16)
    chosen_snaps = _select_progression_snaps(report_l1)

    with sim:
        dev = torch.device(sim.device)
        robot = h["robots"][0]
        ball = h["balls"][0]
        dcam: DirectorCamera = h["director"]
        cam = h["cam"]

        root_t = torch.as_tensor(root_poses, dtype=torch.float32, device=dev)
        # Per-arena dynamic camera orbits tailored to each spot's azimuth!
        base_eyes = np.zeros((16, 3), dtype=np.float32)
        base_tgts = np.zeros((16, 3), dtype=np.float32)
        for i, spot in enumerate(spots):
            rx, ry = float(root_poses[i, 0]), float(root_poses[i, 1])
            side = -1.0 if spot.azimuth_deg >= 0 else 1.0
            # Side-3/4 angle framing BOTH G1 and the hoop in every tile
            base_eyes[i] = [rx - 1.9, ry + side * 3.1, 2.45]
            base_tgts[i] = [0.42 * rx, 0.42 * ry, 1.95]

        dcam.aim_batched(base_eyes, base_tgts, fov_x_deg=62.0)
        _ = _capture_rgb(sim, cam)

        for seg_idx, s_idx in enumerate(chosen_snaps):
            it_num = int(snap_iters[s_idx])
            makes_total = int(report_l1[s_idx]["makes"])
            n_frames = 54 if seg_idx < len(chosen_snaps) - 1 else 78
            # Play steps 0 -> 72 smoothly across n_frames
            for f in range(n_frames):
                prog = f / max(1, n_frames - 1)
                t_step = prog * 74.0
                q_now = np.stack(
                    [_interp_qpos(snap_qpos[s_idx, :, i], t_step) for i in range(16)],
                    axis=0,
                )
                b_now = np.stack(
                    [
                        _interp_ball_pose(snap_ball[s_idx, :, i], t_step)
                        for i in range(16)
                    ],
                    axis=0,
                )

                robot.set_state(
                    env_ids=list(range(16)),
                    root_pose=root_t,
                    qpos=torch.as_tensor(q_now, dtype=torch.float32, device=dev),
                    clear_dynamics=True,
                )
                ball.set_local_pose(
                    torch.as_tensor(b_now, dtype=torch.float32, device=dev)
                )

                # Subtle smooth dolly-in on each tile during flight
                dolly = _smootherstep(prog)
                eyes = base_eyes + dolly * np.array(
                    [[0.45, 0.0, 0.35]], dtype=np.float32
                )
                tgts = base_tgts + dolly * np.array(
                    [[0.30, 0.0, 0.45]], dtype=np.float32
                )
                dcam.aim_batched(eyes, tgts, fov_x_deg=62.0 - 4.0 * dolly)

                tiles = _capture_rgb(sim, cam)  # (16, tile_h, tile_w, 3)

                # Compose crisp 4x4 1920x1080 mosaic with dynamic per-tile emerald glow on swish!
                canvas = np.full((height, width, 3), 12, dtype=np.uint8)
                makes_so_far = 0
                for idx in range(16):
                    r_idx, c_idx = divmod(idx, 4)
                    y0, x0 = r_idx * tile_h, c_idx * tile_w
                    tile = tiles[idx].copy()
                    sc_step = int(snap_score[s_idx, idx])
                    scored_now = sc_step > 0 and t_step >= sc_step
                    if scored_now:
                        makes_so_far += 1
                    # Highlight border (emerald on swish, dark slate otherwise)
                    bcol = (40, 235, 145) if scored_now else (28, 36, 52)
                    bw = 3 if scored_now else 1
                    tile[:bw, :] = bcol
                    tile[-bw:, :] = bcol
                    tile[:, :bw] = bcol
                    tile[:, -bw:] = bcol
                    canvas[y0 : y0 + tile_h, x0 : x0 + tile_w] = tile

                # Annotate compact spot labels & live SWISH badges on the 4x4 grid
                c_img = Image.fromarray(canvas).convert("RGBA")
                f_sm = _font(14, bold=True)
                for idx in range(16):
                    r_idx, c_idx = divmod(idx, 4)
                    y0, x0 = r_idx * tile_h, c_idx * tile_w
                    sc_step = int(snap_score[s_idx, idx])
                    scored_now = sc_step > 0 and t_step >= sc_step
                    spot_short = spots[idx].label.split(" ")[0]
                    dist_s = f"{spots[idx].distance_m:.2f}m"
                    _alpha_rect(
                        c_img,
                        (x0 + 8, y0 + tile_h - 32, x0 + 188, y0 + tile_h - 8),
                        fill=(8, 12, 22, 175),
                        radius=6,
                    )
                    d_c = ImageDraw.Draw(c_img)
                    d_c.text(
                        (x0 + 14, y0 + tile_h - 29),
                        f"{spot_short} · {dist_s}",
                        fill=(220, 235, 250, 255),
                        font=f_sm,
                    )
                    if scored_now:
                        shot_t = str(
                            report_l1[s_idx]["spots"][idx].get("shot_type", "SWISH")
                        )
                        tag_txt = "SWISH" if shot_t == "SWISH" else "RIM-IN"
                        tag_col = (
                            (55, 245, 160) if shot_t == "SWISH" else (255, 205, 75)
                        )
                        tag_w = max(78, _text_width(d_c, tag_txt, f_sm) + 22)
                        _alpha_rect(
                            c_img,
                            (x0 + tile_w - tag_w - 8, y0 + 8, x0 + tile_w - 8, y0 + 34),
                            fill=(12, 36, 24, 215),
                            outline=(*tag_col, 255),
                            radius=6,
                            width=2,
                        )
                        d_c = ImageDraw.Draw(c_img)
                        tw_t = _text_width(d_c, tag_txt, f_sm)
                        d_c.text(
                            (x0 + tile_w - tag_w - 8 + (tag_w - tw_t) // 2, y0 + 12),
                            tag_txt,
                            fill=(*tag_col, 255),
                            font=f_sm,
                        )

                comp = np.asarray(c_img.convert("RGB"))
                badge_col = (
                    (40, 235, 145)
                    if makes_total == 16
                    else ((255, 165, 50) if makes_total > 0 else (245, 85, 75))
                )
                comp = _draw_top_pill(
                    comp,
                    f"ACT I · 16-ARENA GPU PARALLEL CONVERGENCE  (ITER {it_num:3d} / {snap_iters[-1]})",
                    f"16 distinct half-court spots ({min_d:.2f}m–{max_d:.2f}m, -62° to +62°) optimized in one batched DexUni adjoint pass",
                    badge=f"MAKES: {makes_so_far:2d} / 16",
                    badge_rgb=badge_col,
                )
                comp = _draw_convergence_inset(comp, history, it_num, makes_so_far, 16)
                frames.append(comp)

                if seg_idx == len(chosen_snaps) - 1 and f == n_frames - 14:
                    Image.fromarray(comp).save(output_dir / "still_01_16spot_wall.png")

    seg_path = output_dir / "seg_act1_wall.mp4"
    with imageio.get_writer(
        seg_path,
        fps=30,
        codec="libx264",
        quality=9,
        macro_block_size=None,
        ffmpeg_params=["-pix_fmt", "yuv420p"],
    ) as writer:
        for fr in frames:
            writer.append_data(fr)
    print(
        f"[PASS 1 WALL DONE] {len(frames)} frames in {time.perf_counter()-t0:.1f}s -> {seg_path}",
        flush=True,
    )
    return seg_path


# ----------------------------------------------------------------------------
# PASS 2: Act 0 + Act 2 (16-Arc Dome) + Act 3 (Bullet-Time) + Act 4 (16-Robot Wave)
# ----------------------------------------------------------------------------


def render_hero_acts(
    data_dir: Path,
    output_dir: Path,
    *,
    renderer: str = "rt",
    spp: int = 16,
    width: int = 1920,
    height: int = 1080,
    theme: str = "arena",
) -> dict[str, Path]:
    """Render Acts 0, 2, 3, and 4 at Full-HD 1080p offline path tracing."""
    import imageio.v2 as imageio

    output_dir.mkdir(parents=True, exist_ok=True)
    data = _load_director_data(data_dir)
    spots = data["spots"]
    snap_iters = data["snapshot_iters"]
    snap_ball = data["snapshot_rec_ball"]  # (S, T+1, 16, 7)
    snap_qpos = data["snapshot_rec_qpos"]  # (S, T+1, 16, 29)
    snap_score = data["snapshot_score_step"]  # (S, 16)
    root_poses = data["robot_root_pose"]  # (16, 7)
    history = data["meta"]["history"]
    report = data["report"]
    meta = data["meta"]
    is_v2 = meta.get("shot_style") == "overhead_jumpshot_v2"

    # Pick the best visual hero spot (prefer Free-Throw/Mid-Range/Slot swish with smallest error)
    hero_i, hero_info = _pick_hero_spot(report)
    hero_sc = int(snap_score[-1, hero_i]) if snap_score[-1, hero_i] > 0 else 58

    # Load recorded DexUni CableObject net trajectories if available (168 cotton segments!)
    cable_npz = output_dir / "wave_cable_net.npz"
    cable_rest: np.ndarray | None = None
    cable_wave: np.ndarray | None = None
    cable_half_lens: np.ndarray | None = None
    if cable_npz.exists():
        c_rec = np.load(cable_npz, allow_pickle=False)
        cable_rest = c_rec["rest_poses"]
        cable_wave = c_rec["wave_poses"]
        cable_half_lens = c_rec["seg_half_lens"]

    t0 = time.perf_counter()
    sim, h = _build_showcase_sim(
        num_envs=1,
        width=width,
        height=height,
        renderer=renderer,
        spp=spp,
        num_robots_per_env=16,
        num_balls_per_env=16,
        num_arc_pools=4,  # red, amber, cyan, emerald
        beads_per_arc=12,
        num_trail_beads=16,
        cable_seg_half_lens=cable_half_lens,
        spots=spots,
        theme=theme,
    )

    out_paths: dict[str, Path] = {}
    with sim:
        dev = torch.device(sim.device)
        robots = h["robots"]
        balls = h["balls"]
        arc_pools = h["arc_pools"]
        trail_beads = h["trail_beads"]
        net_segs = h["net_segs"]
        dcam: DirectorCamera = h["director"]
        cam = h["cam"]

        def _apply_net_poses(seg_poses: np.ndarray | None) -> None:
            if seg_poses is None or not net_segs:
                return
            for k_l, loop_objs in enumerate(net_segs):
                for j_s, seg_obj in enumerate(loop_objs):
                    seg_obj.set_local_pose(_pose7_to_tensor(seg_poses[k_l, j_s], dev))

        _apply_net_poses(cable_rest)

        def _hide_all_arcs() -> None:
            for pool in arc_pools:
                for obj in pool:
                    obj.set_local_pose(_hide_pose(dev))

        def _hide_all_trails() -> None:
            for obj in trail_beads:
                obj.set_local_pose(_hide_pose(dev))

        def _hide_all_balls() -> None:
            for obj in balls:
                obj.set_local_pose(_hide_pose(dev))

        def _set_arc_pool(
            pool_idx: int, snap_idx: int, max_progress: float = 1.0
        ) -> None:
            pool = arc_pools[pool_idx]
            rb = snap_ball[snap_idx]
            for i in range(16):
                for b in range(12):
                    frac_b = b / 11.0
                    if frac_b > max_progress:
                        pool[i * 12 + b].set_local_pose(_hide_pose(dev))
                    else:
                        stp = (4.0 if is_v2 else 10.0) + frac_b * (
                            52.0 if is_v2 else 48.0
                        )
                        p = _interp_ball_pose(rb[:, i], stp)
                        if p[2] < 0.35 or p[0] > 0.55:
                            pool[i * 12 + b].set_local_pose(_hide_pose(dev))
                        else:
                            pool[i * 12 + b].set_local_pose(_pose7_to_tensor(p, dev))

        # ------------------------------------------------------------------
        # ACT 0: Opening Crane Reveal (3.0 s = 90 frames)
        # ------------------------------------------------------------------
        _hide_all_arcs()
        _hide_all_trails()
        _hide_all_balls()
        for i in range(16):
            if i == hero_i:
                robots[i].set_state(
                    env_ids=[0],
                    root_pose=_pose7_to_tensor(root_poses[i], dev),
                    qpos=_pose7_to_tensor(snap_qpos[-1, 0, i], dev),
                    clear_dynamics=True,
                )
                balls[i].set_local_pose(_pose7_to_tensor(snap_ball[-1, 0, i], dev))
            else:
                robots[i].set_state(
                    env_ids=[0], root_pose=_hide_pose(dev), clear_dynamics=True
                )

        # Warm up 1 RT frame
        dcam.aim((-6.0, -4.4, 1.35), (-0.8, 0.0, 1.85), fov_x_deg=60.0)
        _ = _capture_rgb(sim, cam)

        act0_frames: list[np.ndarray] = []
        n0 = 90
        for f in range(n0):
            s = _smootherstep(f / (n0 - 1))
            ang = math.radians(-38.0 + 26.0 * s)
            rad = 6.9 - 0.8 * s
            eye = np.array(
                [
                    -0.8 + rad * math.cos(math.pi + ang),
                    rad * math.sin(math.pi + ang),
                    1.25 + 2.15 * s,
                ]
            )
            tgt = np.array([-1.2 + 0.9 * s, 0.0, (1.46 if is_v2 else 1.35) + 0.68 * s])
            dcam.aim(eye, tgt, fov_x_deg=58.0 + 4.0 * s)
            fr = _capture_rgb(sim, cam)[0]
            fade = min(1.0, f / 18.0) * min(1.0, (n0 - 1 - f) / 14.0)
            act0_frames.append(_draw_opening_title(fr, fade, meta=meta))
        Image.fromarray(act0_frames[55]).save(output_dir / "still_00_opening_arena.png")
        p0 = output_dir / "seg_act0_opening.mp4"
        with imageio.get_writer(
            p0,
            fps=30,
            codec="libx264",
            quality=9,
            macro_block_size=None,
            ffmpeg_params=["-pix_fmt", "yuv420p"],
        ) as w:
            for fr in act0_frames:
                w.append_data(fr)
        out_paths["act0"] = p0
        print(
            f"[ACT 0 DONE] {len(act0_frames)} frames ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

        # ------------------------------------------------------------------
        # ACT 2: Shared-Court 16-Arc Cathedral Dome Convergence (8.0 s = 240 frames)
        # ------------------------------------------------------------------
        _hide_all_arcs()
        _hide_all_trails()
        _hide_all_balls()
        # Show all 16 G1s standing ready around the half-court!
        for i in range(16):
            robots[i].set_state(
                env_ids=[0],
                root_pose=_pose7_to_tensor(root_poses[i], dev),
                qpos=_pose7_to_tensor(snap_qpos[-1, 0, i], dev),
                clear_dynamics=True,
            )

        act2_frames: list[np.ndarray] = []
        # 4 stages across 240 frames (60 frames each):
        # Stage 0: Iter 0 (Red Chaos)
        # Stage 1: Iter 30 (Amber Tightening, keeping dim Red)
        # Stage 2: Iter 85 (Cyan Converging)
        # Stage 3: Iter 134 (16-Arc Emerald Cathedral Dome + 16 live balls swishing!)
        final_makes = int(report["level1"][-1]["makes"])
        prog_snaps = _select_progression_snaps(report["level1"])
        s0, s1, s2, s3 = (
            prog_snaps[0],
            prog_snaps[min(1, len(prog_snaps) - 1)],
            prog_snaps[min(2, len(prog_snaps) - 1)],
            prog_snaps[-1],
        )
        dome_stages = [
            (s0, 0, f"ITER {snap_iters[s0]} · INITIAL CHAOS (RED)"),
            (s1, 1, f"ITER {snap_iters[s1]} · GRADIENT PULL (AMBER)"),
            (s2, 2, f"ITER {snap_iters[s2]} · LOCKING ONTO RIM (CYAN)"),
            (
                s3,
                3,
                f"ITER {snap_iters[s3]} · CONVERGED EMERALD DOME ({final_makes}/16 MAKES)",
            ),
        ]
        total_a2 = 240
        g_idx = 0
        for st_idx, (s_idx, pool_idx, stage_lbl) in enumerate(dome_stages):
            n_seg = 56 if st_idx < 3 else 72
            it_num = int(snap_iters[s_idx])
            makes_s = int(report["level1"][s_idx]["makes"])
            for f in range(n_seg):
                g_prog = g_idx / max(1, total_a2 - 1)
                f_prog = f / max(1, n_seg - 1)
                # Sweeping elevated orbital crane around the entire half-court (-48 deg -> +42 deg)
                orbit_ang = math.radians(-48.0 + 90.0 * _smootherstep(g_prog))
                r_orb = 7.4 - 0.9 * _smootherstep(g_prog)
                eye = np.array(
                    [
                        -0.8 - r_orb * math.cos(orbit_ang),
                        r_orb * math.sin(orbit_ang),
                        4.25 - 0.65 * _smootherstep(g_prog),
                    ]
                )
                tgt = np.array([-0.85, 0.0, 2.05])
                dcam.aim(eye, tgt, fov_x_deg=64.0)

                # Animate current stage's 16 arcs growing out & balls flying along them!
                t_step = min(74.0, f_prog * 76.0)
                _set_arc_pool(
                    pool_idx,
                    s_idx,
                    max_progress=min(1.0, max(0.05, (t_step - 8.0) / 54.0)),
                )
                for i in range(16):
                    q_i = _interp_qpos(snap_qpos[s_idx, :, i], t_step)
                    b_i = _interp_ball_pose(snap_ball[s_idx, :, i], t_step)
                    robots[i].set_state(
                        env_ids=[0],
                        root_pose=_pose7_to_tensor(root_poses[i], dev),
                        qpos=_pose7_to_tensor(q_i, dev),
                        clear_dynamics=True,
                    )
                    balls[i].set_local_pose(_pose7_to_tensor(b_i, dev))

                fr = _capture_rgb(sim, cam)[0]
                bcol = (
                    (40, 235, 145)
                    if st_idx == 3
                    else ((60, 215, 250) if st_idx == 2 else (255, 155, 50))
                )
                fr = _draw_top_pill(
                    fr,
                    f"ACT II · SHARED-COURT 16-ARC CONVERGENCE  |  {stage_lbl}",
                    "All 16 independent physical rollouts overlaid on one court showing gradient-driven arc convergence",
                    badge=f"MAKES: {makes_s:2d} / 16",
                    badge_rgb=bcol,
                )
                fr = _draw_convergence_inset(fr, history, it_num, makes_s, 16)
                act2_frames.append(fr)
                if st_idx == 3 and f == n_seg - 14:
                    Image.fromarray(fr).save(output_dir / "still_02_cathedral_dome.png")
                g_idx += 1

        p2 = output_dir / "seg_act2_dome.mp4"
        with imageio.get_writer(
            p2,
            fps=30,
            codec="libx264",
            quality=9,
            macro_block_size=None,
            ffmpeg_params=["-pix_fmt", "yuv420p"],
        ) as w:
            for fr in act2_frames:
                w.append_data(fr)
        out_paths["act2"] = p2
        print(
            f"[ACT 2 DONE] {len(act2_frames)} frames ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

        # ------------------------------------------------------------------
        # ACT 3: Hero Shot Bullet-Time Swish (9.5 s = 285 frames)
        # ------------------------------------------------------------------
        _hide_all_arcs()
        _hide_all_trails()
        _hide_all_balls()
        for i in range(16):
            if i != hero_i:
                robots[i].set_state(
                    env_ids=[0], root_pose=_hide_pose(dev), clear_dynamics=True
                )

        rb_h = snap_ball[-1, :, hero_i]  # (91, 7)
        rq_h = snap_qpos[-1, :, hero_i]  # (91, 29)
        rp_h = root_poses[hero_i]
        # Basis vectors in hero robot's local frame so camera offsets work at ANY azimuth!
        az_h = math.atan2(-rp_h[1], -rp_h[0])
        fwd_h = np.array([math.cos(az_h), math.sin(az_h), 0.0], dtype=np.float32)
        side_h = np.array([-math.sin(az_h), math.cos(az_h), 0.0], dtype=np.float32)

        act3_frames: list[np.ndarray] = []

        # Phase 3A: Slow-Mo Shooting Form & Hand-Ball Contact Release Closeup
        if is_v2:
            # Right-side 3/4 shooting-arm hero orbit showcasing the rock-steady overhead jump shot:
            # frames 0..34: ultra-crisp 0.10x release (steps 0 -> 5, 0.00s..0.10s)
            # frames 35..94: 0.28x overhead extend + gooseneck wrist flick + statue-steady hold (steps 5 -> 21.5)
            n3a = 95
            right_h = -side_h
            roll_h = hero_info.get("waist_roll_span_deg", 0.1)
            spin_h = hero_info.get("backspin_rad_s", 22.0)
            for f in range(n3a):
                p = f / max(1, n3a - 1)
                if f < 35:
                    t_step = 5.0 * (f / 34.0)
                    badge_3a = "0.10× LIFT & RELEASE"
                else:
                    t_step = 5.0 + 16.5 * ((f - 35) / max(1, n3a - 36))
                    badge_3a = "0.28× GOOSENECK HOLD"
                q_now = _interp_qpos(rq_h, t_step)
                b_now = _interp_ball_pose(rb_h, t_step)
                robots[hero_i].set_state(
                    env_ids=[0],
                    root_pose=_pose7_to_tensor(rp_h, dev),
                    qpos=_pose7_to_tensor(q_now, dev),
                    clear_dynamics=True,
                )
                balls[hero_i].set_local_pose(_pose7_to_tensor(b_now, dev))

                s_orb = _smootherstep(p)
                eye = (
                    np.array([rp_h[0], rp_h[1], 1.42 + 0.24 * s_orb], dtype=np.float32)
                    + right_h * (2.55 + 0.30 * s_orb)
                    + fwd_h * (0.45 - 1.25 * s_orb)
                )
                # Frame full athletic upright torso, high overhead shooting arm, and rising ball cleanly below top HUD
                tgt_base = (
                    np.array([rp_h[0], rp_h[1], 1.38 + 0.14 * s_orb], dtype=np.float32)
                    + fwd_h * 0.20
                )
                tgt = _lerp(
                    tgt_base,
                    np.minimum(
                        b_now[:3], np.array([10.0, 10.0, 2.02], dtype=np.float32)
                    ),
                    0.22 * (1.0 - s_orb),
                )
                dcam.aim(eye, tgt, fov_x_deg=54.0)
                fr = _capture_rgb(sim, cam)[0]
                fr = _draw_top_pill(
                    fr,
                    f"ACT III · OVERHEAD JUMP-SHOT FORM  ·  {hero_info['label']}",
                    f"Rock-steady upright torso (roll {roll_h:.2f}°) · gooseneck follow-through · +{spin_h:.1f} rad/s backspin",
                    badge=badge_3a,
                    badge_rgb=(65, 205, 255) if f < 35 else (55, 235, 165),
                )
                act3_frames.append(fr)
                if f == 28:
                    Image.fromarray(fr).save(output_dir / "still_03_hero_release.png")
            t_b_start = 10.0
        else:
            n3a = 85
            for f in range(n3a):
                p = f / max(1, n3a - 1)
                t_step = p * 17.5
                q_now = _interp_qpos(rq_h, t_step)
                b_now = _interp_ball_pose(rb_h, t_step)
                robots[hero_i].set_state(
                    env_ids=[0],
                    root_pose=_pose7_to_tensor(rp_h, dev),
                    qpos=_pose7_to_tensor(q_now, dev),
                    clear_dynamics=True,
                )
                balls[hero_i].set_local_pose(_pose7_to_tensor(b_now, dev))

                ang = math.radians(-58.0 + 44.0 * _smootherstep(p))
                dist_c = 1.85 + 0.30 * _smootherstep(p)
                eye = (
                    rp_h[:3]
                    + fwd_h * (0.35 + dist_c * math.cos(ang))
                    + side_h * (dist_c * math.sin(ang))
                    + np.array([0.0, 0.0, 0.28 + 0.55 * _smootherstep(p)])
                )
                tgt = _lerp(
                    rp_h[:3] + fwd_h * 0.25 + np.array([0.0, 0.0, 0.16]),
                    b_now[:3],
                    0.72,
                )
                dcam.aim(eye, tgt, fov_x_deg=54.0)
                fr = _capture_rgb(sim, cam)[0]
                fr = _draw_top_pill(
                    fr,
                    f"ACT III · HERO SHOT  ·  {hero_info['label']}",
                    "0.35× Slow-Mo Hand-Ball Physical Contact Acceleration (condim=4, zero scripted ball velocity)",
                    badge="0.35× RELEASE",
                    badge_rgb=(65, 205, 255),
                )
                act3_frames.append(fr)
                if f == 34:
                    Image.fromarray(fr).save(output_dir / "still_03_hero_release.png")
            t_b_start = 17.5

        # Phase 3B: 0.65x Chasing Crane Along Parabolic Arc (85 frames -> hero_sc - 7)
        t_b_end = float(max(36, hero_sc - 7))
        n3b = 85
        for f in range(n3b):
            p = f / max(1, n3b - 1)
            t_step = t_b_start + p * (t_b_end - t_b_start)
            q_now = _interp_qpos(rq_h, t_step)
            b_now = _interp_ball_pose(rb_h, t_step)
            robots[hero_i].set_state(
                env_ids=[0],
                root_pose=_pose7_to_tensor(rp_h, dev),
                qpos=_pose7_to_tensor(q_now, dev),
                clear_dynamics=True,
            )
            balls[hero_i].set_local_pose(_pose7_to_tensor(b_now, dev))

            # Update glowing trailing beads right behind the soaring basketball
            min_trail_step = 4.0 if is_v2 else 12.0
            for k, bead in enumerate(trail_beads):
                ts_k = t_step - (k + 1) * 1.15
                if ts_k >= min_trail_step:
                    bead.set_local_pose(
                        _pose7_to_tensor(_interp_ball_pose(rb_h, ts_k), dev)
                    )
                else:
                    bead.set_local_pose(_hide_pose(dev))

            # Smooth sweeping crane tracking the ball toward the rim
            s = _smootherstep(p)
            eye_start = (
                rp_h[:3] + fwd_h * 0.4 + side_h * (-2.6) + np.array([0.0, 0.0, 1.55])
            )
            eye_end = np.array([-1.55, -1.75, 3.45], dtype=np.float32)
            eye = _lerp(eye_start, eye_end, s)
            tgt = _lerp(
                b_now[:3], np.array([0.0, 0.0, 3.05], dtype=np.float32), 0.35 + 0.55 * s
            )
            dcam.aim(eye, tgt, fov_x_deg=56.0 - 10.0 * s)
            fr = _capture_rgb(sim, cam)[0]
            fr = _draw_top_pill(
                fr,
                f"ACT III · BALLISTIC FLIGHT TRACKING  ·  APEX {hero_info['apex_z_m']:.2f} m",
                "Pure free-flight parabolic trajectory after verified zero-impulse detachment",
                badge="0.65× CHASE CAM",
                badge_rgb=(255, 190, 65),
            )
            act3_frames.append(fr)

        # Phase 3C is rendered live by render_bullettime_cable_act() using DexUni CableObject!
        p3ab = output_dir / "seg_act3ab_hero.mp4"
        with imageio.get_writer(
            p3ab,
            fps=30,
            codec="libx264",
            quality=9,
            macro_block_size=None,
            ffmpeg_params=["-pix_fmt", "yuv420p"],
        ) as w:
            for fr in act3_frames:
                w.append_data(fr)
        out_paths["act3ab"] = p3ab
        print(
            f"[ACT 3A+3B DONE] {len(act3_frames)} frames ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

        # ------------------------------------------------------------------
        # ACT 4: 16-Robot "All-Around-The-World" Wave Finale + End Card (10.5 s = 315 frames)
        # ------------------------------------------------------------------
        _hide_all_trails()
        _hide_all_arcs()
        # Keep subtle emerald dome arcs visible during the wave finale!
        _set_arc_pool(3, -1, max_progress=1.0)

        start_delays_s = _wave_start_delays_s(spots)

        act4_frames: list[np.ndarray] = []
        n4_live = 240  # 8.0 s live wave
        for f in range(n4_live):
            t_sec = f / 30.0
            p = f / max(1, n4_live - 1)
            if cable_wave is not None and f < len(cable_wave):
                _apply_net_poses(cable_wave[f])
            swish_count = 0
            for i in range(16):
                t_local = t_sec - start_delays_s[i]
                t_step = max(0.0, min(88.0, t_local / 0.02))
                q_i = _interp_qpos(snap_qpos[-1, :, i], t_step)
                b_i = _interp_ball_pose(snap_ball[-1, :, i], t_step)
                robots[i].set_state(
                    env_ids=[0],
                    root_pose=_pose7_to_tensor(root_poses[i], dev),
                    qpos=_pose7_to_tensor(q_i, dev),
                    clear_dynamics=True,
                )
                balls[i].set_local_pose(_pose7_to_tensor(b_i, dev))
                sc_i = int(snap_score[-1, i])
                if sc_i > 0 and t_step >= sc_i:
                    swish_count += 1

            # Grand cinematic crane: start wide behind arc, sweep right-to-left, swoop toward hoop!
            s = _smootherstep(p)
            ang = math.radians(36.0 - 76.0 * s)
            rad = 7.8 - 3.6 * (s**1.3)
            eye = np.array(
                [
                    -0.6 - rad * math.cos(ang),
                    rad * math.sin(ang),
                    3.85 - 0.55 * s,
                ]
            )
            tgt = np.array([-1.4 + 1.45 * s, 0.0, 1.85 + 1.15 * s])
            dcam.aim(eye, tgt, fov_x_deg=66.0 - 12.0 * s)

            fr = _capture_rgb(sim, cam)[0]
            fr = _draw_top_pill(
                fr,
                "ACT IV · ALL-AROUND-THE-WORLD 16-SPOT WAVE FINALE",
                "16 independent physical DexUni rollouts composited with +0.13s stadium wave stagger",
                badge=f"MAKES: {swish_count:2d} / 16",
                badge_rgb=(45, 240, 150) if swish_count == 16 else (70, 215, 255),
            )
            act4_frames.append(fr)
            if f == 128:
                Image.fromarray(fr).save(output_dir / "still_05_wave_finale.png")

        # 2.5 s (75 frames) smooth hold + cinematic summary end card
        last_live = act4_frames[-1]
        for f in range(75):
            a_card = _smootherstep(min(1.0, f / 22.0))
            fade_out = 1.0 - _smootherstep(max(0.0, (f - 56) / 18.0))
            card = _draw_end_card(last_live, report, meta, a_card)
            act4_frames.append((card.astype(np.float32) * fade_out).astype(np.uint8))
        Image.fromarray(_draw_end_card(last_live, report, meta, 1.0)).save(
            output_dir / "still_06_end_card.png"
        )

        p4 = output_dir / "seg_act4_finale.mp4"
        with imageio.get_writer(
            p4,
            fps=30,
            codec="libx264",
            quality=9,
            macro_block_size=None,
            ffmpeg_params=["-pix_fmt", "yuv420p"],
        ) as w:
            for fr in act4_frames:
                w.append_data(fr)
        out_paths["act4"] = p4
        print(
            f"[ACT 4 DONE] {len(act4_frames)} frames ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    return out_paths


# ----------------------------------------------------------------------------
# PASS 3: Stitch All 5 Acts with Cinema Cross-Dissolves + Contact Sheet PNG
# ----------------------------------------------------------------------------


def render_compare_cut(
    data_dir: Path,
    output_dir: Path,
    *,
    renderer: str = "rt",
    spp: int = 12,
    width: int = 1920,
    height: int = 1080,
    theme: str = "studio",
) -> Path:
    """Render a compact ~19s 4-beat Before/After comparison film in native DexSim RT.

    Showcases a single hero Unitree G1 spot through 4 crisp beats:
      1. Beat 1 (Iter 0, Unoptimized): wide court view showing the initial low/off-target miss.
      2. Beat 2 (Converged, 0.40x): close-up orbit on G1's hands & overhead contact release.
      3. Beat 3 (Converged): wide broadcast tracking shot of the full high-arc swish.
      4. Beat 4 (Converged, 0.22x): rim close-up with LIVE 240 Hz DexUni ``CableObject`` net.
    """
    import imageio.v2 as imageio

    output_dir.mkdir(parents=True, exist_ok=True)
    data = _load_director_data(data_dir)
    spots = data["spots"]
    snap_ball = data["snapshot_rec_ball"]  # (S, T+1, N, 7)
    snap_qpos = data["snapshot_rec_qpos"]  # (S, T+1, N, 29)
    snap_score = data["snapshot_score_step"]  # (S, N)
    root_poses = data["robot_root_pose"]  # (N, 7)
    report = data["report"]

    hero_i, hero_info = _pick_hero_spot(report)
    hero_spot = spots[hero_i]
    hero_root = root_poses[hero_i]
    hero_sc = int(snap_score[-1, hero_i]) if snap_score[-1, hero_i] > 0 else 56
    rb_init = snap_ball[0, :, hero_i]
    rq_init = snap_qpos[0, :, hero_i]
    rb_opt = snap_ball[-1, :, hero_i]
    rq_opt = snap_qpos[-1, :, hero_i]
    dr_txt, ent_txt = _format_hero_overlay_metrics(hero_info)
    hero_shot_type = str(hero_info.get("shot_type", "MISS"))
    compare_badge = (
        "PURE SWISH"
        if hero_shot_type == "SWISH"
        else (hero_shot_type if bool(hero_info.get("scored")) else "MISS")
    )
    compare_badge_rgb = (
        (45, 240, 150)
        if hero_shot_type == "SWISH"
        else ((255, 205, 75) if bool(hero_info.get("scored")) else (245, 92, 86))
    )

    t0 = time.perf_counter()
    sim, h = _build_showcase_sim(
        num_envs=1,
        width=width,
        height=height,
        renderer=renderer,
        spp=spp,
        num_robots_per_env=1,
        num_balls_per_env=1,
        spots=spots,
        theme=theme,
    )
    beat_frames: list[list[np.ndarray]] = [[], [], []]
    with sim:
        dev = torch.device(sim.device)
        robot = h["robots"][0]
        ball = h["balls"][0]
        dcam: DirectorCamera = h["director"]
        cam = h["cam"]

        rx, ry = float(hero_root[0]), float(hero_root[1])
        side_sign = -1.0 if ry >= 0.0 else 1.0
        # Warm up 1 RT frame
        robot.set_state(
            env_ids=[0],
            root_pose=_pose7_to_tensor(hero_root, dev),
            qpos=_pose7_to_tensor(rq_init[0], dev),
            clear_dynamics=True,
        )
        ball.set_local_pose(_pose7_to_tensor(rb_init[0], dev))
        dcam.aim(
            (rx - 1.6, ry + side_sign * 4.5, 2.2), (-0.7, 0.0, 1.9), fov_x_deg=56.0
        )
        _ = _capture_rgb(sim, cam)

        # Beat 1: Iter 0 unoptimized miss (120 frames = 4.0s)
        n_b1 = 120
        for f in range(n_b1):
            p = f / max(1, n_b1 - 1)
            sim_t = p * min(float(len(rb_init) - 2), 68.0)
            robot.set_state(
                env_ids=[0],
                root_pose=_pose7_to_tensor(hero_root, dev),
                qpos=_pose7_to_tensor(_interp_qpos(rq_init, sim_t), dev),
                clear_dynamics=True,
            )
            ball.set_local_pose(
                _pose7_to_tensor(_interp_ball_pose(rb_init, sim_t), dev)
            )
            eye = np.array([rx - 2.4 + 0.5 * p, ry + side_sign * 5.8, 2.05 + 0.15 * p])
            tgt = np.array([0.48 * rx, 0.30 * ry, 1.78 + 0.15 * p])
            dcam.aim(eye, tgt, fov_x_deg=60.0)
            fr = _capture_rgb(sim, cam)[0]
            fr = _draw_top_pill(
                fr,
                f"BEFORE OPTIMIZATION · ITER 0 ({hero_spot.label})",
                "Initial unoptimized Unitree G1 overhead stroke · 100% physical DexUni rollout",
                badge="ITER 0 · MISS",
                badge_rgb=(255, 100, 85),
            )
            beat_frames[0].append(fr)
            if f == int(n_b1 * 0.45):
                Image.fromarray(fr).save(output_dir / "compare_beat1_miss.png")

        # Beat 2: Converged close-up slow-mo release (105 frames = 3.5s)
        n_b2 = 105
        for f in range(n_b2):
            p = f / max(1, n_b2 - 1)
            sim_t = 1.0 + p * 16.0
            robot.set_state(
                env_ids=[0],
                root_pose=_pose7_to_tensor(hero_root, dev),
                qpos=_pose7_to_tensor(_interp_qpos(rq_opt, sim_t), dev),
                clear_dynamics=True,
            )
            bp = _interp_ball_pose(rb_opt, sim_t)
            ball.set_local_pose(_pose7_to_tensor(bp, dev))
            ang_c = math.radians(side_sign * (62.0 + 34.0 * _smootherstep(p)))
            eye = np.array(
                [
                    rx + 1.95 * math.cos(ang_c),
                    ry + 1.95 * math.sin(ang_c),
                    1.55 + 0.25 * _smootherstep(p),
                ]
            )
            tgt = np.array(
                [
                    rx + 0.28,
                    ry + 0.12 * (bp[1] - ry),
                    1.42 + 0.35 * _smootherstep(p),
                ]
            )
            dcam.aim(eye, tgt, fov_x_deg=48.0)
            fr = _capture_rgb(sim, cam)[0]
            fr = _draw_top_pill(
                fr,
                "AFTER DEXUNI ADJOINT · CONTACT RELEASE (0.40×)",
                "17-DOF upper-body B-spline optimized via GPU analytic adjoint · zero scripted velocity",
                badge="DEXUNI ADJOINT",
                badge_rgb=(60, 210, 255),
            )
            beat_frames[1].append(fr)
            if f == int(n_b2 * 0.48):
                Image.fromarray(fr).save(output_dir / "compare_beat2_release.png")

        # Beat 3: Converged wide tracking arc (125 frames = 4.2s)
        n_b3 = 125
        for f in range(n_b3):
            p = f / max(1, n_b3 - 1)
            sim_t = p * min(float(len(rb_opt) - 2), float(hero_sc + 14))
            robot.set_state(
                env_ids=[0],
                root_pose=_pose7_to_tensor(hero_root, dev),
                qpos=_pose7_to_tensor(_interp_qpos(rq_opt, sim_t), dev),
                clear_dynamics=True,
            )
            bp = _interp_ball_pose(rb_opt, sim_t)
            ball.set_local_pose(_pose7_to_tensor(bp, dev))
            eye = np.array([rx - 2.3 + 0.6 * p, ry + side_sign * 5.9, 2.15 + 0.20 * p])
            tgt = np.array([0.45 * rx + 0.25 * bp[0], 0.25 * ry, 1.88 + 0.30 * p])
            dcam.aim(eye, tgt, fov_x_deg=60.0)
            fr = _capture_rgb(sim, cam)[0]
            fr = _draw_top_pill(
                fr,
                f"AFTER DEXUNI ADJOINT · FULL ARC ({hero_spot.label})",
                f"Radial error {dr_txt} · entry angle {ent_txt} · 16-segment hollow rim",
                badge=compare_badge,
                badge_rgb=compare_badge_rgb,
            )
            beat_frames[2].append(fr)
            if f == int(n_b3 * 0.45):
                Image.fromarray(fr).save(output_dir / "compare_beat3_arc.png")

    # Beat 4: Live 240 Hz DexUni CableObject deformable net bullet-time swish
    p_bt = render_bullettime_cable_act(
        data_dir,
        output_dir,
        renderer=renderer,
        spp=spp,
        width=width,
        height=height,
        theme=theme,
    )
    reader = imageio.get_reader(p_bt)
    bt_frames = [fr for fr in reader]
    reader.close()
    if bt_frames:
        Image.fromarray(bt_frames[len(bt_frames) // 2]).save(
            output_dir / "compare_beat4_swish.png"
        )

    master = beat_frames[0]
    for seg in (beat_frames[1], beat_frames[2], bt_frames):
        if seg:
            master = _cross_dissolve(master, seg, n_blend=8)

    out_mp4 = output_dir / "diffshot_compare_1080p.mp4"
    with imageio.get_writer(
        out_mp4,
        fps=30,
        codec="libx264",
        quality=9,
        macro_block_size=None,
        ffmpeg_params=["-pix_fmt", "yuv420p"],
    ) as writer:
        for fr in master:
            writer.append_data(fr)

    print(
        f"[COMPARE CUT DONE] {len(master)} frames ({len(master) / 30.0:.1f}s @ 30fps, theme={theme}) "
        f"in {time.perf_counter() - t0:.1f}s -> {out_mp4}",
        flush=True,
    )
    return out_mp4


def assemble_final_film(output_dir: Path) -> Path:
    """Stitch Acts 0..4 (combining Act 3A/3B + live Cable Act 3C) into the master 1080p MP4."""
    import imageio.v2 as imageio

    # Splice Act 3A/3B + live DexUni CableObject Act 3C into seg_act3_bullettime.mp4
    p3ab = output_dir / "seg_act3ab_hero.mp4"
    p3c = output_dir / "seg_act3c_bullettime_cable.mp4"
    if p3ab.exists() and p3c.exists():
        r_ab = imageio.get_reader(p3ab)
        f_ab = [fr for fr in r_ab]
        r_ab.close()
        r_c = imageio.get_reader(p3c)
        f_c = [fr for fr in r_c]
        r_c.close()
        act3_comb = _cross_dissolve(f_ab, f_c, n_blend=4)
        with imageio.get_writer(
            output_dir / "seg_act3_bullettime.mp4",
            fps=30,
            codec="libx264",
            quality=9,
            macro_block_size=None,
            ffmpeg_params=["-pix_fmt", "yuv420p"],
        ) as w3:
            for fr in act3_comb:
                w3.append_data(fr)

    seg_names = [
        "seg_act0_opening.mp4",
        "seg_act1_wall.mp4",
        "seg_act2_dome.mp4",
        "seg_act3_bullettime.mp4",
        "seg_act4_finale.mp4",
    ]
    master: list[np.ndarray] = []
    for name in seg_names:
        p = output_dir / name
        if not p.exists():
            continue
        reader = imageio.get_reader(p)
        seg = [frame for frame in reader]
        reader.close()
        master = seg if not master else _cross_dissolve(master, seg, n_blend=10)

    final_mp4 = output_dir / "diffshot_directors_cut_1080p_rt.mp4"
    with imageio.get_writer(
        final_mp4,
        fps=30,
        codec="libx264",
        quality=9,
        macro_block_size=None,
        ffmpeg_params=["-pix_fmt", "yuv420p"],
    ) as writer:
        for fr in master:
            writer.append_data(fr)

    # Also build a crisp 2x3 storyboard contact sheet from the 6 rendered stills
    still_names = [
        "still_00_opening_arena.png",
        "still_01_16spot_wall.png",
        "still_02_cathedral_dome.png",
        "still_03_hero_release.png",
        "still_04_bullettime_swish.png",
        "still_05_wave_finale.png",
    ]
    stills = [
        Image.open(output_dir / s) for s in still_names if (output_dir / s).exists()
    ]
    if len(stills) == 6:
        tw, th = 640, 360
        sheet = Image.new("RGB", (tw * 3, th * 2 + 54), (10, 14, 24))
        d = ImageDraw.Draw(sheet)
        d.text(
            (20, 14),
            "EmbodiChain × DexUni Adjoint · 16-Spot Overhead Jump-Shot Director's Cut (Zero-Firefly RT + Cable Net)",
            fill=(235, 246, 255),
            font=_font(22, bold=True),
        )
        for idx, im in enumerate(stills):
            r, c = divmod(idx, 3)
            sheet.paste(
                im.resize((tw, th), Image.Resampling.LANCZOS), (c * tw, 54 + r * th)
            )
        sheet.save(output_dir / "directors_cut_storyboard.png")

    print(
        f"[ASSEMBLE DONE] {len(master)} frames ({len(master)/30.0:.1f}s @ 30fps) -> {final_mp4}",
        flush=True,
    )
    return final_mp4


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Render Full-HD Offline Ray-Traced Director's Cut Demo for 16-spot differentiable shooting."
    )
    parser.add_argument(
        "--pass",
        dest="render_pass",
        choices=(
            "all",
            "compare",
            "lookdev",
            "cable_sim",
            "wall",
            "hero",
            "bullettime",
            "assemble",
        ),
        default="all",
    )
    parser.add_argument(
        "--theme",
        choices=("arena", "studio"),
        default="arena",
        help="Arena aesthetic: 'arena' (dark NBA stadium) or 'studio' (bright EmbodiChain gym).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("outputs/diffshot_director_data"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/diffshot_director_demo"),
    )
    parser.add_argument(
        "--renderer",
        choices=("rt", "hybrid", "fast-rt"),
        default="rt",
    )
    parser.add_argument("--spp", type=int, default=16)
    parser.add_argument("--wall-spp", type=int, default=12)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    args = parser.parse_args(argv)

    if args.render_pass == "compare":
        render_compare_cut(
            args.data_dir,
            args.output,
            renderer=args.renderer,
            spp=args.spp,
            width=args.width,
            height=args.height,
            theme=args.theme,
        )
    elif args.render_pass == "lookdev":
        render_lookdev_stills(
            args.data_dir,
            args.output,
            renderer=args.renderer,
            spp=max(args.spp, 24),
            width=args.width,
            height=args.height,
            theme=args.theme,
        )
    elif args.render_pass == "cable_sim":
        simulate_wave_cable_net(args.data_dir, args.output)
    elif args.render_pass == "wall":
        render_wall_act(
            args.data_dir,
            args.output,
            renderer=args.renderer,
            spp=args.wall_spp,
            width=args.width,
            height=args.height,
            theme=args.theme,
        )
    elif args.render_pass == "hero":
        render_hero_acts(
            args.data_dir,
            args.output,
            renderer=args.renderer,
            spp=args.spp,
            width=args.width,
            height=args.height,
            theme=args.theme,
        )
    elif args.render_pass == "bullettime":
        render_bullettime_cable_act(
            args.data_dir,
            args.output,
            renderer=args.renderer,
            spp=args.spp,
            width=args.width,
            height=args.height,
            theme=args.theme,
        )
    elif args.render_pass == "assemble":
        assemble_final_film(args.output)
    elif args.render_pass == "all":
        # Run each pass in a clean fresh subprocess so Vulkan/OptiX & DexUni memory resets cleanly.
        for sub_pass in ("cable_sim", "wall", "hero", "bullettime"):
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "embodichain",
                    "run-example",
                    "sim/diffshot/director_demo",
                    "--pass",
                    sub_pass,
                    "--theme",
                    args.theme,
                    "--data-dir",
                    str(args.data_dir),
                    "--output",
                    str(args.output),
                    "--renderer",
                    args.renderer,
                    "--spp",
                    str(args.spp),
                    "--wall-spp",
                    str(args.wall_spp),
                    "--width",
                    str(args.width),
                    "--height",
                    str(args.height),
                ],
                check=True,
            )
        assemble_final_film(args.output)


if __name__ == "__main__":
    main()
