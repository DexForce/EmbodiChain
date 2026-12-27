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

"""Enriched indoor NBA basketball arena assets, PBR textures, and studio lighting.

Generates high-resolution procedural PBR textures (maple hardwood court planks
with gloss roughness & normal maps, pebbled leather basketball with recessed
black rubber seams, glowing courtside LED ribbon banners, and a digital ``24``
shot-clock face) and constructs a complete 360-degree indoor stadium shell,
transmissive tempered-glass backboard, hydraulic stanchion, woven net,
bleachers, sideline props, and physically based rectangular area lighting
tuned for EmbodiChain's offline path tracer (``renderer="rt"`` + OptiX + ACES).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from embodichain.lab.sim import SimulationManager
from embodichain.lab.sim.cfg import (
    CableObjectCfg,
    CablePhysicsCfg,
    DenoisingCfg,
    LightCfg,
    NewtonCollisionPropertiesCfg,
    NewtonRigidBodyMaterialCfg,
    RenderCfg,
    VisualObjectCfg,
)
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.sim.shapes import (
    CubeCfg,
    CylinderCfg,
    MeshCfg,
    PlaneCfg,
    SphereCfg,
)

from .scoring import HoopGeometryCfg

__all__ = [
    "ARENA_TEXTURE_CACHE_DIR",
    "add_deformable_cable_net",
    "add_enriched_arena_lighting",
    "add_enriched_arena_visuals",
    "build_basketball_material",
    "build_offline_rt_render_cfg",
    "ensure_arena_textures",
]

ARENA_TEXTURE_CACHE_DIR = (
    Path.home() / ".cache" / "embodichain" / "diffshot_arena_textures_v4"
)


def _build_torus_mesh(
    major_radius: float,
    minor_radius: float,
    *,
    n_major: int = 64,
    n_minor: int = 24,
    visual_material: VisualMaterialCfg | None = None,
) -> MeshCfg:
    """Build a watertight smooth 3D torus in the horizontal XY plane."""
    u = np.linspace(0.0, 2.0 * math.pi, n_major, endpoint=False, dtype=np.float32)
    v = np.linspace(0.0, 2.0 * math.pi, n_minor, endpoint=False, dtype=np.float32)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    cos_u, sin_u = np.cos(uu), np.sin(uu)
    cos_v, sin_v = np.cos(vv), np.sin(vv)
    r_ring = major_radius + minor_radius * cos_v

    verts = np.stack([r_ring * cos_u, r_ring * sin_u, minor_radius * sin_v], axis=-1)
    norms = np.stack([cos_v * cos_u, cos_v * sin_u, sin_v], axis=-1)

    i0 = np.arange(n_major, dtype=np.int32)[:, None]
    i1 = (i0 + 1) % n_major
    j0 = np.arange(n_minor, dtype=np.int32)[None, :]
    j1 = (j0 + 1) % n_minor

    v00 = (i0 * n_minor + j0).reshape(-1)
    v10 = (i1 * n_minor + j0).reshape(-1)
    v11 = (i1 * n_minor + j1).reshape(-1)
    v01 = (i0 * n_minor + j1).reshape(-1)
    tris = np.concatenate(
        [np.stack([v00, v10, v11], axis=-1), np.stack([v00, v11, v01], axis=-1)],
        axis=0,
    )

    return MeshCfg(
        vertices=verts.reshape(-1, 3),
        triangles=tris,
        normals=norms.reshape(-1, 3),
        visual_material=visual_material,
    )


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _generate_maple_hardwood_textures(cache_dir: Path) -> dict[str, str]:
    """Generate seamless 1024x1024 NBA maple hardwood albedo, roughness, and normal maps."""
    albedo_p = cache_dir / "maple_albedo.png"
    rough_p = cache_dir / "maple_roughness.png"
    normal_p = cache_dir / "maple_normal.png"
    if albedo_p.exists() and rough_p.exists() and normal_p.exists():
        return {
            "albedo": str(albedo_p),
            "roughness": str(rough_p),
            "normal": str(normal_p),
        }

    rng = np.random.default_rng(2026)
    h, w = 1024, 1024
    num_rows = 32
    row_h = h // num_rows

    albedo = np.zeros((h, w, 3), dtype=np.float32)
    rough = np.full((h, w), 0.17, dtype=np.float32)
    height = np.ones((h, w), dtype=np.float32)

    x_grid = np.linspace(0.0, 2.0 * math.pi, w, endpoint=False)
    for r in range(num_rows):
        y0, y1 = r * row_h, (r + 1) * row_h
        # Staggered plank joints (3–4 planks per row)
        n_planks = 4
        offset = int(rng.integers(0, w // n_planks))
        step = w // n_planks
        joints = [(offset + k * step) % w for k in range(n_planks)]
        joints_sorted = sorted(joints)
        segs = (
            [(0, joints_sorted[0])]
            + [
                (joints_sorted[k], joints_sorted[k + 1])
                for k in range(len(joints_sorted) - 1)
            ]
            + [(joints_sorted[-1], w)]
        )

        for seg_idx, (x0, x1) in enumerate(segs):
            if x1 <= x0:
                continue
            # Authentic warm honey-maple tone variation across planks
            tone = float(rng.uniform(-0.085, 0.085))
            warm = float(rng.uniform(-0.025, 0.030))
            base = np.array(
                [0.77 + tone + warm, 0.59 + tone * 0.85, 0.36 + tone * 0.65],
                dtype=np.float32,
            )
            # Fine longitudinal wood grain waves
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            freq_y = float(rng.uniform(2.5, 5.5))
            yy = np.linspace(0.0, freq_y * math.pi, y1 - y0)[:, None]
            xx = x_grid[x0:x1][None, :]
            grain = 0.024 * np.sin(
                yy + 0.35 * np.sin(2.0 * xx + phase)
            ) + 0.012 * np.sin(2.7 * yy + phase * 1.3)
            plank_rgb = np.clip(base[None, None, :] + grain[..., None], 0.15, 0.96)
            albedo[y0:y1, x0:x1] = plank_rgb

            plank_rough = float(rng.uniform(0.14, 0.22))
            rough[y0:y1, x0:x1] = np.clip(plank_rough - 0.15 * grain, 0.11, 0.30)

        # Subtle horizontal plank seam groove
        albedo[y0 : y0 + 2, :] *= 0.85
        rough[y0 : y0 + 2, :] = 0.36
        height[y0 : y0 + 2, :] = 0.55
        # Subtle vertical end-joint grooves
        for jx in joints_sorted:
            jx1 = min(w, jx + 2)
            albedo[y0:y1, jx:jx1] *= 0.87
            rough[y0:y1, jx:jx1] = 0.35
            height[y0:y1, jx:jx1] = 0.60

    # Convert heightfield to tangent-space normal map
    gx = np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)
    gy = np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)
    strength = 1.6
    nx = -gx * strength
    ny = -gy * strength
    nz = np.ones_like(height)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz)
    normal = np.stack(
        (0.5 * (nx / nlen + 1.0), 0.5 * (ny / nlen + 1.0), 0.5 * (nz / nlen + 1.0)),
        axis=-1,
    )

    Image.fromarray((np.clip(albedo, 0, 1) * 255).astype(np.uint8)).save(albedo_p)
    r_u8 = (np.clip(rough, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(np.stack((r_u8, r_u8, r_u8), axis=-1)).save(rough_p)
    Image.fromarray((np.clip(normal, 0, 1) * 255).astype(np.uint8)).save(normal_p)
    return {
        "albedo": str(albedo_p),
        "roughness": str(rough_p),
        "normal": str(normal_p),
    }


def _generate_basketball_textures(cache_dir: Path) -> dict[str, str]:
    """Generate authentic 1024x512 pebbled leather basketball albedo/roughness/normal maps."""
    albedo_p = cache_dir / "basketball_albedo.png"
    rough_p = cache_dir / "basketball_roughness.png"
    normal_p = cache_dir / "basketball_normal.png"
    if albedo_p.exists() and rough_p.exists() and normal_p.exists():
        return {
            "albedo": str(albedo_p),
            "roughness": str(rough_p),
            "normal": str(normal_p),
        }

    h, w = 512, 1024
    # Spherical coordinates on unit sphere (u -> lon in [-pi, pi], v -> lat in [0, pi])
    u = np.linspace(-math.pi, math.pi, w, endpoint=False)[None, :]
    v = np.linspace(0.0, math.pi, h)[:, None]
    sx = np.sin(v) * np.cos(u)
    sy = np.sin(v) * np.sin(u)
    sz = np.cos(v)

    # Classic 8-panel regulation basketball black rubber channels:
    # 1. Equatorial seam (z = 0)
    # 2. Primary meridional seam (y = 0)
    # 3. Two curved dumbbell side seams (|x| - 0.42 * y^2 = 0.56)
    seam_w = 0.026
    d_eq = np.abs(sz)
    d_mer = np.abs(sy)
    # Curved side ribs in x-y-z space
    d_side = np.abs(np.abs(sx) - (0.52 + 0.34 * (sy**2)))
    seam_dist = np.minimum(np.minimum(d_eq, d_mer), d_side)
    seam_mask = np.clip(1.0 - (seam_dist - seam_w * 0.55) / (seam_w * 0.45), 0.0, 1.0)

    # Fine leather pebble micro-dimples (isotropic trigonometric lattice + noise)
    rng = np.random.default_rng(7)
    pebble = (
        0.5
        + 0.25 * np.sin(72.0 * u) * np.sin(72.0 * v)
        + 0.15 * np.sin(110.0 * (sx + sy)) * np.cos(110.0 * sz)
        + 0.10 * rng.standard_normal((h, w))
    ).astype(np.float32)
    pebble = np.clip(pebble, 0.0, 1.0)

    # Deep NBA full-grain orange leather + matte charcoal rubber ribs
    leather_col = np.array([0.82, 0.27, 0.045], dtype=np.float32)
    rib_col = np.array([0.04, 0.04, 0.045], dtype=np.float32)
    albedo = (leather_col[None, None, :] * (0.90 + 0.16 * pebble[..., None])) * (
        1.0 - seam_mask[..., None]
    ) + rib_col[None, None, :] * seam_mask[..., None]

    rough = (0.48 + 0.10 * (1.0 - pebble)) * (1.0 - seam_mask) + 0.72 * seam_mask
    height = (0.85 + 0.15 * pebble) * (1.0 - seam_mask) + 0.15 * seam_mask

    gx = np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)
    gy = np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)
    nx, ny, nz = -gx * 2.2, -gy * 2.2, np.ones_like(height)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz)
    normal = np.stack(
        (0.5 * (nx / nlen + 1.0), 0.5 * (ny / nlen + 1.0), 0.5 * (nz / nlen + 1.0)),
        axis=-1,
    )

    Image.fromarray((np.clip(albedo, 0, 1) * 255).astype(np.uint8)).save(albedo_p)
    r_u8 = (np.clip(rough, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(np.stack((r_u8, r_u8, r_u8), axis=-1)).save(rough_p)
    Image.fromarray((np.clip(normal, 0, 1) * 255).astype(np.uint8)).save(normal_p)
    return {
        "albedo": str(albedo_p),
        "roughness": str(rough_p),
        "normal": str(normal_p),
    }


def _generate_arena_signage_textures(cache_dir: Path) -> dict[str, str]:
    """Generate courtside LED ribbon, shot clock, jumbotron, and EmbodiChain studio banners."""
    ribbon_p = cache_dir / "led_ribbon.png"
    clock_p = cache_dir / "shot_clock_24.png"
    jumbo_p = cache_dir / "jumbotron_banner.png"
    studio_wall_p = cache_dir / "studio_embodichain_wall.png"
    studio_ec_p = cache_dir / "studio_ec_badge.png"
    if (
        ribbon_p.exists()
        and clock_p.exists()
        and jumbo_p.exists()
        and studio_wall_p.exists()
        and studio_ec_p.exists()
    ):
        return {
            "ribbon": str(ribbon_p),
            "clock": str(clock_p),
            "jumbotron": str(jumbo_p),
            "studio_wall": str(studio_wall_p),
            "studio_ec": str(studio_ec_p),
        }

    # 1. Courtside LED ribbon banner
    rw, rh = 2048, 256
    r_img = Image.new("RGB", (rw, rh), (8, 14, 28))
    r_draw = ImageDraw.Draw(r_img)
    r_draw.rectangle([(0, 0), (rw, 16)], fill=(0, 210, 255))
    r_draw.rectangle([(0, rh - 16), (rw, rh)], fill=(255, 130, 25))
    f_big = _load_font(86)
    f_sub = _load_font(44)
    r_draw.text(
        (56, 46),
        "EMBODICHAIN   ·   DEXUNI ADJOINT   ·   DIFFSHOT",
        fill=(240, 248, 255),
        font=f_big,
    )
    r_draw.text(
        (60, 156),
        "DIFFERENTIABLE MUJOCO GPU ADJOINT   |   16-SPOT PARALLEL OPTIMIZATION   |   OFFLINE PATH TRACING",
        fill=(80, 225, 255),
        font=f_sub,
    )
    # Subtle LED scanlines; rotate 180 deg to match CubeCfg side-face UV orientation.
    arr = np.asarray(r_img, dtype=np.float32)
    arr[::4, :, :] *= 0.84
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).transpose(
        Image.Transpose.ROTATE_180
    ).save(ribbon_p)

    # 2. Digital red "24" shot clock
    cw, ch = 512, 256
    c_img = Image.new("RGB", (cw, ch), (8, 8, 12))
    c_draw = ImageDraw.Draw(c_img)
    c_draw.rectangle([(8, 8), (cw - 8, ch - 8)], outline=(235, 45, 35), width=8)
    f_clk = _load_font(175)
    c_draw.text((138, 24), "24", fill=(255, 55, 30), font=f_clk)
    c_img.transpose(Image.Transpose.ROTATE_180).save(clock_p)

    # 3. Overhead Arena Jumbotron Banner
    jw, jh = 1024, 512
    j_img = Image.new("RGB", (jw, jh), (10, 16, 30))
    j_draw = ImageDraw.Draw(j_img)
    j_draw.rectangle([(12, 12), (jw - 12, jh - 12)], outline=(0, 200, 255), width=6)
    j_draw.rectangle([(12, 12), (jw - 12, 104)], fill=(18, 32, 62))
    j_draw.text(
        (48, 34),
        "EMBODICHAIN ARENA · DEXUNI PHYSICS",
        fill=(110, 230, 255),
        font=_load_font(42),
    )
    j_draw.text((54, 155), "DIFFSHOT", fill=(255, 255, 255), font=_load_font(118))
    j_draw.text(
        (56, 305),
        "GPU ANALYTIC ADJOINT SHOOTING",
        fill=(255, 168, 52),
        font=_load_font(48),
    )
    j_draw.text(
        (56, 388),
        "ZERO SCRIPTED BALL VELOCITY · PURE CONTACT",
        fill=(180, 215, 245),
        font=_load_font(34),
    )
    j_img.transpose(Image.Transpose.ROTATE_180).save(jumbo_p)

    # 4. Bright Studio Architectural Wall Branding ("EmbodiChain" on matte slate)
    sw, sh = 1024, 256
    s_img = Image.new("RGB", (sw, sh), (22, 34, 48))
    s_draw = ImageDraw.Draw(s_img)
    s_draw.rectangle([(0, sh - 18), (sw, sh)], fill=(0, 151, 146))
    s_draw.text((92, 62), "EmbodiChain", fill=(248, 244, 224), font=_load_font(120))
    s_img.transpose(Image.Transpose.ROTATE_180).save(studio_wall_p)

    # 5. Studio End-Wall "EC" Banner
    ew, eh = 512, 768
    e_img = Image.new("RGB", (ew, eh), (12, 60, 88))
    e_draw = ImageDraw.Draw(e_img)
    e_draw.rectangle([(0, eh - 36), (ew, eh)], fill=(255, 175, 34))
    e_draw.text((76, 235), "EC", fill=(250, 246, 228), font=_load_font(240))
    e_img.transpose(Image.Transpose.ROTATE_180).save(studio_ec_p)

    return {
        "ribbon": str(ribbon_p),
        "clock": str(clock_p),
        "jumbotron": str(jumbo_p),
        "studio_wall": str(studio_wall_p),
        "studio_ec": str(studio_ec_p),
    }


def ensure_arena_textures(cache_dir: Path | None = None) -> dict[str, dict[str, str]]:
    """Create (or reuse cached) PBR textures for the enriched NBA indoor arena."""
    root = cache_dir or ARENA_TEXTURE_CACHE_DIR
    root.mkdir(parents=True, exist_ok=True)
    return {
        "maple": _generate_maple_hardwood_textures(root),
        "basketball": _generate_basketball_textures(root),
        "signage": _generate_arena_signage_textures(root),
    }


def build_offline_rt_render_cfg(
    *,
    renderer: str = "rt",
    spp: int = 16,
    exposure: float = 0.92,
) -> RenderCfg:
    """Build firefly-minimized offline path-tracing RenderCfg with OptiX denoising & ACES."""
    if renderer == "rt":
        return RenderCfg(
            renderer="rt",
            spp=spp,
            denoising=DenoisingCfg(window="off", offscreen="optix"),
            tone_mapping_enabled=True,
            tone_mapping_type="aces",
            tone_mapping_exposure=exposure,
            min_bounces=2,
            max_bounces=5,
        )
    if renderer == "hybrid":
        return RenderCfg(
            renderer="hybrid",
            spp=max(1, min(spp, 8)),
            denoising=DenoisingCfg(window="off", offscreen="optix"),
            tone_mapping_enabled=True,
            tone_mapping_type="aces",
            tone_mapping_exposure=exposure,
        )
    return RenderCfg(
        renderer=renderer,  # type: ignore[arg-type]
        tone_mapping_enabled=True,
        tone_mapping_type="aces",
        tone_mapping_exposure=exposure,
    )


def build_basketball_material(
    uid: str = "basketball_pebbled_leather",
    textures: dict[str, dict[str, str]] | None = None,
) -> VisualMaterialCfg:
    """Return authentic pebbled orange leather basketball PBR material with black ribs."""
    tex = (textures or ensure_arena_textures())["basketball"]
    return VisualMaterialCfg(
        uid=uid,
        base_color=[1.0, 1.0, 1.0, 1.0],
        base_color_texture=tex["albedo"],
        roughness=0.52,
        roughness_texture=tex["roughness"],
        normal_texture=tex["normal"],
        metallic=0.0,
    )


def add_enriched_arena_lighting(
    sim: SimulationManager,
    *,
    theme: str = "arena",
) -> None:
    """Add firefly-minimized overhead rectangular softboxes and fill lights.

    Args:
        sim: Target simulation manager.
        theme: Visual environment style: ``"arena"`` (dramatic dark NBA stadium)
            or ``"studio"`` (bright architectural EmbodiChain training gym).
    """
    if not sim.has_native_renderer:
        return

    if theme == "studio":
        # Bright architectural daylight gym softboxes (clean, even illumination, zero fireflies).
        studio_softboxes = [
            (
                "studio_softbox_paint",
                (-1.2, 0.0, 7.1),
                (0.0, 0.0, -1.0),
                4.4,
                3.2,
                62.0,
                (1.0, 0.98, 0.94),
            ),
            (
                "studio_softbox_mid_l",
                (-3.8, 3.6, 7.1),
                (0.05, -0.15, -1.0),
                4.2,
                3.0,
                56.0,
                (0.98, 0.98, 1.0),
            ),
            (
                "studio_softbox_mid_r",
                (-3.8, -3.6, 7.1),
                (0.05, 0.15, -1.0),
                4.2,
                3.0,
                56.0,
                (0.98, 0.98, 1.0),
            ),
            (
                "studio_softbox_back",
                (-6.5, 0.0, 7.1),
                (0.10, 0.0, -1.0),
                4.6,
                3.2,
                54.0,
                (0.97, 0.98, 1.0),
            ),
            (
                "studio_softbox_hoop_key",
                (-1.8, -2.4, 4.8),
                (0.32, 0.42, -0.84),
                3.4,
                2.4,
                48.0,
                (1.0, 0.98, 0.93),
            ),
            (
                "studio_softbox_hero_rim",
                (-1.6, 3.2, 4.9),
                (0.20, -0.52, -0.82),
                3.6,
                2.4,
                44.0,
                (0.92, 0.97, 1.0),
            ),
        ]
        for uid, pos, direction, rw, rh, inten, col in studio_softboxes:
            sim.add_light(
                LightCfg(
                    uid=uid,
                    light_type="rect",
                    init_pos=pos,
                    direction=direction,
                    rect_width=rw,
                    rect_height=rh,
                    color=col,
                    intensity=inten,
                    enable_shadow=True,
                )
            )
        sim.add_light(
            LightCfg(
                uid="studio_daylight_fill",
                light_type="direction",
                direction=(-0.22, 0.30, -1.0),
                color=(0.88, 0.94, 1.0),
                intensity=1.65,
                enable_shadow=False,
            )
        )
        sim.add_light(
            LightCfg(
                uid="studio_bounce_fill",
                light_type="direction",
                direction=(0.30, -0.28, -0.88),
                color=(1.0, 0.96, 0.90),
                intensity=0.85,
                enable_shadow=False,
            )
        )
        return

    # 1. Broad overhead & hoop-side NBA LED softbox banks (large area lights eliminate
    #    pinpoint caustic fireflies while delivering crisp maple reflections & soft shadows).
    softboxes = [
        (
            "arena_softbox_paint",
            (-1.8, 0.0, 7.2),
            (0.0, 0.0, -1.0),
            4.6,
            2.6,
            44.0,
            (1.0, 0.96, 0.91),
        ),
        (
            "arena_softbox_wing_l",
            (-3.8, 3.6, 7.2),
            (0.12, -0.22, -1.0),
            4.2,
            2.2,
            36.0,
            (1.0, 0.96, 0.92),
        ),
        (
            "arena_softbox_wing_r",
            (-3.8, -3.6, 7.2),
            (0.12, 0.22, -1.0),
            4.2,
            2.2,
            36.0,
            (1.0, 0.96, 0.92),
        ),
        (
            "arena_softbox_topkey",
            (-6.2, 0.0, 7.2),
            (0.15, 0.0, -1.0),
            4.6,
            2.2,
            34.0,
            (0.97, 0.96, 1.0),
        ),
        (
            "arena_softbox_hoop",
            (-1.6, -1.4, 5.4),
            (0.35, 0.30, -0.88),
            2.8,
            2.0,
            32.0,
            (1.0, 0.97, 0.92),
        ),
    ]
    for uid, pos, direction, rw, rh, inten, col in softboxes:
        sim.add_light(
            LightCfg(
                uid=uid,
                light_type="rect",
                init_pos=pos,
                direction=direction,
                rect_width=rw,
                rect_height=rh,
                color=col,
                intensity=inten,
                enable_shadow=True,
            )
        )

    # 2. Balanced directional arena bowl fills so dark bleachers stay legible with zero fireflies.
    sim.add_light(
        LightCfg(
            uid="arena_fill_dir",
            light_type="direction",
            direction=(-0.25, 0.35, -1.0),
            color=(0.76, 0.85, 1.0),
            intensity=1.05,
            enable_shadow=False,
        )
    )
    sim.add_light(
        LightCfg(
            uid="arena_back_fill_dir",
            light_type="direction",
            direction=(0.35, -0.35, -0.85),
            color=(0.72, 0.80, 0.96),
            intensity=0.48,
            enable_shadow=False,
        )
    )


def add_deformable_cable_net(
    sim: SimulationManager,
    hoop: HoopGeometryCfg,
    *,
    n_loops: int = 12,
    n_pts_per_loop: int = 15,
    net_len: float = 0.44,
    cable_radius: float = 0.0046,
) -> list[Any]:
    """Attach 12 catenary ``CableObject`` cotton loops forming a real NBA deformable net.

    Requires ``solver_type="dexuni"`` on CUDA with ``requires_grad=False``. Each
    loop spans 132 deg between two rim hooks (pinned via ``fixed_segments``), so
    under gravity all 12 cords settle into an authentic hyperboloid funnel whose
    waist (~9.6 cm) is narrower than the 12.13 cm basketball radius, ensuring
    every swish physically stretches and whips the net.
    """
    rx, ry, rz = hoop.rim_center
    r_top = hoop.rim_inner_radius + 0.002
    z_top = rz - 0.016

    mat_cotton = VisualMaterialCfg(
        uid="cable_cotton_net_mat",
        base_color=[0.95, 0.95, 0.93, 1.0],
        roughness=0.86,
        metallic=0.0,
    )
    cable_attrs = CablePhysicsCfg(
        density=260.0,
        stretch_stiffness=2.5e4,
        shear_stiffness=2.5e4,
        bend_stiffness=0.0003,
        twist_stiffness=0.0003,
        stretch_damping=0.45,
        shear_damping=0.45,
        bend_damping=0.0008,
        twist_damping=0.0008,
        collision_props=NewtonCollisionPropertiesCfg(margin=0.002, gap=0.004),
        material_props=NewtonRigidBodyMaterialCfg(
            dynamic_friction=0.22, ke=1.8e4, kd=80.0
        ),
    )
    # Forward compatibility with dexsim-engine >= 0.7.1 CablePhysicsDesc.plasticity
    if not hasattr(cable_attrs, "plasticity"):
        setattr(cable_attrs, "plasticity", None)

    cables: list[Any] = []
    a_span = math.radians(132.0)
    for k in range(n_loops):
        a0 = 2.0 * math.pi * k / n_loops
        a1 = a0 + a_span
        p_start = np.array(
            [rx + r_top * math.cos(a0), ry + r_top * math.sin(a0), z_top]
        )
        p_end = np.array([rx + r_top * math.cos(a1), ry + r_top * math.sin(a1), z_top])

        a_mid = 0.5 * (a0 + a1)
        out_dir = np.array([math.cos(a_mid), math.sin(a_mid), 0.0])
        r_stagger = 0.006 if (k % 2 == 1) else -0.006

        pts = []
        for j in range(n_pts_per_loop):
            t = j / (n_pts_per_loop - 1)
            s = math.sin(math.pi * t)
            base_xy = (1.0 - t) * p_start + t * p_end
            pt = base_xy + out_dir * ((0.012 + r_stagger) * s)
            pt[2] = z_top - net_len * (s**0.95)
            pts.append(pt.tolist())

        n_segs = n_pts_per_loop - 1
        cables.append(
            sim.add_cable_object(
                CableObjectCfg(
                    uid=f"cable_net_loop_{k}",
                    points=np.asarray(pts, dtype=np.float32),
                    radius=cable_radius,
                    fixed_segments=(0, n_segs - 1),
                    collision_filter_span=2,
                    attrs=cable_attrs,
                    render_mode="tube",
                    visual_material=mat_cotton,
                )
            )
        )
    return cables


def add_enriched_arena_visuals(
    sim: SimulationManager,
    hoop: HoopGeometryCfg,
    *,
    spot_positions_xy: list[tuple[float, float]] | None = None,
    textures: dict[str, dict[str, str]] | None = None,
    include_static_net: bool = True,
    theme: str = "arena",
) -> dict[str, Any]:
    """Build the full 360-degree indoor basketball environment, hero glass hoop, and props.

    Args:
        sim: Target simulation manager.
        hoop: Regulation hoop geometry.
        spot_positions_xy: Optional list of court ``(x, y)`` shooting-spot floor markers.
        textures: Optional pre-generated texture dictionary from :func:`ensure_arena_textures`.
        include_static_net: Whether to add a static woven net (set ``False`` when using
            live or recorded DexUni ``CableObject`` net).
        theme: Visual style: ``"arena"`` (dark NBA stadium with bleachers & jumbotron)
            or ``"studio"`` (bright architectural EmbodiChain gym with aqua key,
            warm maple planks, frosted daylight windows, and EmbodiChain/EC branding).
    """
    if not sim.has_native_renderer:
        return {}

    is_studio = theme == "studio"
    tex = textures or ensure_arena_textures()
    visuals: dict[str, Any] = {}

    # Shared PBR materials
    mat_maple = VisualMaterialCfg(
        uid="nba_maple_hardwood",
        base_color=[1.0, 1.0, 1.0, 1.0],
        base_color_texture=tex["maple"]["albedo"],
        roughness=0.26 if is_studio else 0.18,
        roughness_texture=tex["maple"]["roughness"],
        normal_texture=tex["maple"]["normal"],
        metallic=0.0,
    )
    mat_apron = VisualMaterialCfg(
        uid="nba_court_apron",
        base_color=[0.74, 0.56, 0.36, 1.0] if is_studio else [0.05, 0.075, 0.13, 1.0],
        roughness=0.38 if is_studio else 0.58,
        metallic=0.0 if is_studio else 0.04,
    )
    mat_paint = VisualMaterialCfg(
        uid="nba_paint_key",
        base_color=[0.04, 0.59, 0.56, 1.0] if is_studio else [0.09, 0.20, 0.44, 1.0],
        roughness=0.28 if is_studio else 0.22,
        metallic=0.0 if is_studio else 0.02,
    )
    mat_line = VisualMaterialCfg(
        uid="nba_court_line",
        base_color=[0.99, 0.97, 0.90, 1.0] if is_studio else [0.96, 0.97, 0.98, 1.0],
        roughness=0.30 if is_studio else 0.24,
        metallic=0.0,
    )
    mat_gold_accent = VisualMaterialCfg(
        uid="nba_gold_line",
        base_color=[0.99, 0.97, 0.90, 1.0] if is_studio else [0.94, 0.72, 0.22, 1.0],
        roughness=0.28 if is_studio else 0.26,
        metallic=0.0 if is_studio else 0.25,
    )
    mat_rim = VisualMaterialCfg(
        uid="nba_breakaway_rim",
        base_color=[0.96, 0.22, 0.03, 1.0] if is_studio else [0.92, 0.18, 0.04, 1.0],
        roughness=0.20 if is_studio else 0.18,
        metallic=0.35 if is_studio else 0.65,
    )
    mat_glass = VisualMaterialCfg.from_preset(
        "GlassClearSurface", uid="nba_tempered_glass"
    )
    mat_steel = VisualMaterialCfg.from_preset("SteelBrushed", uid="nba_steel_brushed")
    mat_chrome = VisualMaterialCfg.from_preset("ChromePolished", uid="nba_chrome")
    mat_pad = VisualMaterialCfg.from_preset(
        "RubberBlack",
        uid="nba_stanchion_pad",
        base_color=[0.06, 0.13, 0.19, 1.0] if is_studio else [0.07, 0.09, 0.14, 1.0],
    )
    mat_wall = VisualMaterialCfg(
        uid="nba_arena_wall",
        base_color=[0.11, 0.15, 0.20, 1.0] if is_studio else [0.06, 0.07, 0.10, 1.0],
        roughness=0.62 if is_studio else 0.84,
        metallic=0.02 if is_studio else 0.05,
    )
    mat_bleacher = VisualMaterialCfg(
        uid="nba_bleacher_step",
        base_color=[0.09, 0.10, 0.14, 1.0],
        roughness=0.72,
        metallic=0.08,
    )
    mat_seat = VisualMaterialCfg(
        uid="nba_bleacher_seat",
        base_color=[0.14, 0.19, 0.30, 1.0],
        roughness=0.68,
        metallic=0.0,
    )
    mat_net = VisualMaterialCfg(
        uid="nba_woven_net",
        base_color=[0.95, 0.95, 0.93, 1.0],
        roughness=0.82,
        metallic=0.0,
    )
    mat_led_light = VisualMaterialCfg(
        uid="nba_overhead_led_panel",
        base_color=[1.0, 0.98, 0.95, 1.0],
        emissive=[1.0, 0.97, 0.92],
        emissive_intensity=1.2,
        roughness=0.25,
    )
    mat_ribbon = VisualMaterialCfg(
        uid="nba_led_ribbon",
        base_color=[1.0, 1.0, 1.0, 1.0],
        base_color_texture=tex["signage"]["ribbon"],
        emissive=[0.0, 0.0, 0.0],
        emissive_intensity=0.0,
        roughness=0.22,
    )
    mat_clock = VisualMaterialCfg(
        uid="nba_shot_clock_face",
        base_color=[1.0, 1.0, 1.0, 1.0],
        base_color_texture=tex["signage"]["clock"],
        emissive=[0.18, 0.02, 0.01],
        emissive_intensity=0.65,
        roughness=0.22,
    )
    mat_jumbo = VisualMaterialCfg(
        uid="nba_jumbotron_face",
        base_color=[1.0, 1.0, 1.0, 1.0],
        base_color_texture=tex["signage"]["jumbotron"],
        emissive=[0.0, 0.0, 0.0],
        emissive_intensity=0.0,
        roughness=0.25,
    )
    mat_aisle_glow = VisualMaterialCfg(
        uid="nba_aisle_step_led",
        base_color=[1.0, 0.72, 0.25, 1.0],
        emissive=[1.0, 0.65, 0.18],
        emissive_intensity=0.9,
        roughness=0.35,
    )
    mat_rim_led = VisualMaterialCfg(
        uid="nba_backboard_led_strip",
        base_color=[0.95, 0.14, 0.08, 1.0],
        emissive=[0.95, 0.14, 0.06],
        emissive_intensity=0.45,
        roughness=0.22,
    )

    def _add_vis(
        uid: str,
        pos: tuple[float, float, float],
        shape: Any,
        rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> Any:
        obj = sim.add_visual_object(
            VisualObjectCfg(uid=uid, init_pos=pos, init_rot=rot, shape=shape)
        )
        visuals[uid] = obj
        return obj

    # ------------------------------------------------------------------
    # 1. Court floor apron + gleaming maple hardwood deck + painted markings
    # ------------------------------------------------------------------
    _add_vis(
        "arena_apron",
        (-2.0, 0.0, 0.0005),
        PlaneCfg(size=[28.0, 24.0], visual_material=mat_apron),
    )
    _add_vis(
        "nba_hardwood_deck",
        (-3.2, 0.0, 0.002),
        CubeCfg(size=[11.4, 11.4, 0.002], visual_material=mat_maple),
    )

    # Painted key (baseline at x=+1.55m -> free-throw line at x=-3.65m)
    _add_vis(
        "nba_key_fill",
        (-1.05, 0.0, 0.0038),
        CubeCfg(size=[5.20, 4.30, 0.0012], visual_material=mat_paint),
    )
    # Subtle inner gold border on key
    _add_vis(
        "nba_key_gold_l",
        (-1.05, 2.15, 0.0046),
        CubeCfg(size=[5.24, 0.055, 0.001], visual_material=mat_line),
    )
    _add_vis(
        "nba_key_gold_r",
        (-1.05, -2.15, 0.0046),
        CubeCfg(size=[5.24, 0.055, 0.001], visual_material=mat_line),
    )
    _add_vis(
        "nba_ft_line",
        (-3.65, 0.0, 0.0046),
        CubeCfg(size=[0.055, 4.36, 0.001], visual_material=mat_line),
    )
    _add_vis(
        "nba_baseline",
        (1.55, 0.0, 0.0046),
        CubeCfg(size=[0.06, 11.4, 0.001], visual_material=mat_line),
    )
    _add_vis(
        "nba_sideline_l",
        (-3.2, 5.68, 0.0046),
        CubeCfg(size=[11.4, 0.06, 0.001], visual_material=mat_line),
    )
    _add_vis(
        "nba_sideline_r",
        (-3.2, -5.68, 0.0046),
        CubeCfg(size=[11.4, 0.06, 0.001], visual_material=mat_line),
    )
    _add_vis(
        "nba_halfcourt_line",
        (-8.88, 0.0, 0.0046),
        CubeCfg(size=[0.06, 11.4, 0.001], visual_material=mat_line),
    )

    # Lane hash marks along left/right key sides
    for idx, hx in enumerate((-0.45, -1.25, -2.05, -2.85)):
        _add_vis(
            f"lane_hash_l_{idx}",
            (hx, 2.28, 0.0046),
            CubeCfg(size=[0.06, 0.22, 0.001], visual_material=mat_line),
        )
        _add_vis(
            f"lane_hash_r_{idx}",
            (hx, -2.28, 0.0046),
            CubeCfg(size=[0.06, 0.22, 0.001], visual_material=mat_line),
        )

    # Free-throw circle + restricted-area arc + 3-point arc (4.2m perimeter + 5.8m outer arc)
    def _add_floor_arc(
        prefix: str,
        cx: float,
        cy: float,
        radius: float,
        a0: float,
        a1: float,
        segs: int,
        mat: VisualMaterialCfg,
        width: float = 0.052,
    ) -> None:
        for k in range(segs):
            t0 = a0 + (a1 - a0) * k / segs
            t1 = a0 + (a1 - a0) * (k + 1) / segs
            tm = 0.5 * (t0 + t1)
            seg_len = 2.0 * radius * math.sin(abs(t1 - t0) * 0.5) + width * 0.45
            _add_vis(
                f"{prefix}_{k}",
                (cx + radius * math.cos(tm), cy + radius * math.sin(tm), 0.0048),
                CubeCfg(size=[width, seg_len, 0.001], visual_material=mat),
                rot=(0.0, 0.0, math.degrees(tm)),
            )

    _add_floor_arc(
        "ft_circle", -3.65, 0.0, 1.45, 0.0, 2.0 * math.pi, 32, mat_line, width=0.045
    )
    _add_floor_arc(
        "ra_arc",
        0.0,
        0.0,
        1.15,
        math.pi * 0.5,
        math.pi * 1.5,
        18,
        mat_gold_accent,
        width=0.045,
    )
    _add_floor_arc(
        "three_pt_arc",
        0.0,
        0.0,
        4.35,
        math.pi * 0.57,
        math.pi * 1.43,
        36,
        mat_line,
        width=0.058,
    )
    # Corner 3-pt straight extensions to baseline
    cy3 = 4.35 * math.sin(math.pi * 0.57)
    cx3 = 4.35 * math.cos(math.pi * 0.57)
    ext_len = 1.55 - cx3
    _add_vis(
        "three_pt_corner_l",
        (cx3 + 0.5 * ext_len, cy3, 0.0048),
        CubeCfg(size=[ext_len, 0.058, 0.001], visual_material=mat_line),
    )
    _add_vis(
        "three_pt_corner_r",
        (cx3 + 0.5 * ext_len, -cy3, 0.0048),
        CubeCfg(size=[ext_len, 0.058, 0.001], visual_material=mat_line),
    )

    # ------------------------------------------------------------------
    # 2. Hero Tempered-Glass Backboard, Brushed Steel Stanchion, Rim & Woven Net
    # ------------------------------------------------------------------
    rx, ry, rz = hoop.rim_center
    bb_x = hoop.backboard_front_x
    bb_z = hoop.backboard_bottom_z + 0.5 * hoop.backboard_height
    bb_w = hoop.backboard_width
    bb_h = hoop.backboard_height

    # Transmissive tempered glass panel (replaces opaque white box visually!)
    _add_vis(
        "hero_glass_backboard",
        (bb_x + 0.015, ry, bb_z),
        CubeCfg(size=[0.026, bb_w - 0.06, bb_h - 0.06], visual_material=mat_glass),
    )
    # Brushed steel outer backboard frame + glowing red LED perimeter strip
    fw = 0.045
    _add_vis(
        "bb_frame_top",
        (bb_x + 0.015, ry, bb_z + bb_h * 0.5),
        CubeCfg(size=[0.05, bb_w + fw, fw], visual_material=mat_steel),
    )
    _add_vis(
        "bb_frame_bot",
        (bb_x + 0.015, ry, bb_z - bb_h * 0.5),
        CubeCfg(size=[0.055, bb_w + fw, fw + 0.02], visual_material=mat_pad),
    )
    _add_vis(
        "bb_frame_l",
        (bb_x + 0.015, ry + bb_w * 0.5, bb_z),
        CubeCfg(size=[0.05, fw, bb_h], visual_material=mat_steel),
    )
    _add_vis(
        "bb_frame_r",
        (bb_x + 0.015, ry - bb_w * 0.5, bb_z),
        CubeCfg(size=[0.05, fw, bb_h], visual_material=mat_steel),
    )

    # Crisp border & shooter's target square on front glass surface
    fx_surf = bb_x - 0.002
    mat_bb_border = mat_line if is_studio else mat_rim_led
    _add_vis(
        "bb_led_top",
        (fx_surf, ry, bb_z + bb_h * 0.5 - 0.032),
        CubeCfg(size=[0.008, bb_w - 0.05, 0.022], visual_material=mat_bb_border),
    )
    _add_vis(
        "bb_led_bot",
        (fx_surf, ry, bb_z - bb_h * 0.5 + 0.032),
        CubeCfg(size=[0.008, bb_w - 0.05, 0.022], visual_material=mat_bb_border),
    )
    _add_vis(
        "bb_led_l",
        (fx_surf, ry + bb_w * 0.5 - 0.032, bb_z),
        CubeCfg(size=[0.008, 0.022, bb_h - 0.06], visual_material=mat_bb_border),
    )
    _add_vis(
        "bb_led_r",
        (fx_surf, ry - bb_w * 0.5 + 0.032, bb_z),
        CubeCfg(size=[0.008, 0.022, bb_h - 0.06], visual_material=mat_bb_border),
    )

    sq_w, sq_h = 0.59, 0.45
    sq_zc = rz + 0.145
    _add_vis(
        "bb_sq_top",
        (fx_surf, ry, sq_zc + sq_h * 0.5),
        CubeCfg(size=[0.008, sq_w, 0.036], visual_material=mat_line),
    )
    _add_vis(
        "bb_sq_bot",
        (fx_surf, ry, sq_zc - sq_h * 0.5),
        CubeCfg(size=[0.008, sq_w, 0.036], visual_material=mat_line),
    )
    _add_vis(
        "bb_sq_l",
        (fx_surf, ry + sq_w * 0.5, sq_zc),
        CubeCfg(size=[0.008, 0.036, sq_h + 0.036], visual_material=mat_line),
    )
    _add_vis(
        "bb_sq_r",
        (fx_surf, ry - sq_w * 0.5, sq_zc),
        CubeCfg(size=[0.008, 0.036, sq_h + 0.036], visual_material=mat_line),
    )

    # Breakaway orange-red rim (seamless watertight 64x24 smooth 3D torus + steel mounting neck)
    ring_r = hoop.rim_inner_radius + hoop.rim_tube_radius
    _add_vis(
        "hero_rim_torus",
        (rx, ry, rz),
        _build_torus_mesh(
            major_radius=ring_r,
            minor_radius=hoop.rim_tube_radius * 1.08,
            n_major=64,
            n_minor=24,
            visual_material=mat_rim,
        ),
    )
    neck_len = max(0.06, (bb_x - (rx + ring_r)) + 0.02)
    _add_vis(
        "hero_rim_neck",
        (rx + ring_r + 0.5 * neck_len, ry, rz - 0.01),
        CubeCfg(size=[neck_len + 0.02, 0.14, 0.055], visual_material=mat_rim),
    )
    _add_vis(
        "hero_rim_plate",
        (bb_x - 0.004, ry, rz - 0.01),
        CubeCfg(size=[0.018, 0.16, 0.12], visual_material=mat_steel),
    )

    # Optional static woven cotton net (omitted when live/recorded DexUni CableObject net is used)
    if include_static_net:
        net_top_r = hoop.rim_inner_radius + 0.004
        net_bot_r = hoop.rim_inner_radius * 0.60
        net_len = 0.43
        n_strands = 12
        for k in range(n_strands):
            for twist, tag in ((+0.34, "a"), (-0.34, "b")):
                a0 = 2.0 * math.pi * k / n_strands
                a1 = a0 + twist
                p0 = np.array(
                    [
                        rx + net_top_r * math.cos(a0),
                        ry + net_top_r * math.sin(a0),
                        rz - 0.015,
                    ]
                )
                p1 = np.array(
                    [
                        rx + net_bot_r * math.cos(a1),
                        ry + net_bot_r * math.sin(a1),
                        rz - 0.015 - net_len,
                    ]
                )
                mid = 0.5 * (p0 + p1)
                vec = p1 - p0
                L = float(np.linalg.norm(vec))
                vx, vy, vz = (vec / L).tolist()
                tilt_x = math.degrees(math.atan2(vy, -vz))
                tilt_y = math.degrees(math.atan2(-vx, math.hypot(vy, vz)))
                _add_vis(
                    f"hero_net_{k}_{tag}",
                    (float(mid[0]), float(mid[1]), float(mid[2])),
                    CylinderCfg(
                        radius=0.0042, half_height=L * 0.5, visual_material=mat_net
                    ),
                    rot=(tilt_x, tilt_y, 0.0),
                )

    # Hydraulic NBA Stanchion + Padded Base + Digital 24 Shot Clock (cleanly behind glass!)
    post_x = bb_x + 1.48
    _add_vis(
        "stanchion_pad_base",
        (post_x + 0.15, ry, 0.58),
        CubeCfg(size=[1.35, 1.05, 1.16], visual_material=mat_pad),
    )
    _add_vis(
        "stanchion_main_mast",
        (post_x, ry, 2.05),
        CubeCfg(size=[0.24, 0.24, 3.35], visual_material=mat_pad),
    )
    _add_vis(
        "stanchion_boom",
        (bb_x + 0.84, ry, bb_z + 0.05),
        CubeCfg(size=[1.30, 0.18, 0.20], visual_material=mat_steel),
    )
    _add_vis(
        "stanchion_diag_strut",
        (bb_x + 0.94, ry, bb_z - 0.65),
        CubeCfg(size=[0.10, 0.10, 1.50], visual_material=mat_chrome),
        rot=(0.0, 38.0, 0.0),
    )
    # Rear glass mounting H-brackets cleanly behind the glass panel (never poking through!)
    _add_vis(
        "bb_rear_bar_l",
        (bb_x + 0.11, ry + 0.52, bb_z),
        CubeCfg(size=[0.08, 0.06, 0.82], visual_material=mat_steel),
    )
    _add_vis(
        "bb_rear_bar_r",
        (bb_x + 0.11, ry - 0.52, bb_z),
        CubeCfg(size=[0.08, 0.06, 0.82], visual_material=mat_steel),
    )
    _add_vis(
        "bb_rear_cross",
        (bb_x + 0.15, ry, bb_z),
        CubeCfg(size=[0.08, 1.16, 0.10], visual_material=mat_steel),
    )

    # Top-mounted 24-second Shot Clock above backboard
    sc_z = bb_z + bb_h * 0.5 + 0.42
    _add_vis(
        "shot_clock_pole",
        (bb_x + 0.12, ry, sc_z - 0.22),
        CylinderCfg(radius=0.032, half_height=0.22, visual_material=mat_steel),
    )
    _add_vis(
        "shot_clock_box",
        (bb_x + 0.08, ry, sc_z),
        CubeCfg(size=[0.22, 0.62, 0.36], visual_material=mat_pad),
    )
    _add_vis(
        "shot_clock_display",
        (bb_x - 0.035, ry, sc_z),
        CubeCfg(size=[0.01, 0.56, 0.30], visual_material=mat_clock),
    )

    # ------------------------------------------------------------------
    # 3. 360-Degree Indoor Arena Architecture, Bleachers, LED Ribbons & Roof Trusses
    # ------------------------------------------------------------------
    # 4 acoustic arena perimeter walls (encloses entire 360° camera orbit)
    _add_vis(
        "wall_baseline",
        (8.2, 0.0, 4.8),
        CubeCfg(size=[0.4, 24.0, 10.0], visual_material=mat_wall),
    )
    _add_vis(
        "wall_far_end",
        (-12.5, 0.0, 4.8),
        CubeCfg(size=[0.4, 24.0, 10.0], visual_material=mat_wall),
    )
    _add_vis(
        "wall_left",
        (-2.1, 10.8, 4.8),
        CubeCfg(size=[21.2, 0.4, 10.0], visual_material=mat_wall),
    )
    _add_vis(
        "wall_right",
        (-2.1, -10.8, 4.8),
        CubeCfg(size=[21.2, 0.4, 10.0], visual_material=mat_wall),
    )
    _add_vis(
        "arena_ceiling",
        (-2.1, 0.0, 9.6),
        CubeCfg(size=[21.2, 22.0, 0.3], visual_material=mat_wall),
    )

    if is_studio:
        # Clean bright EmbodiChain architectural training gym (padded lower walls,
        # aqua rail, frosted daylight windows, warm baseline wood slats, EmbodiChain/EC branding).
        mat_studio_pad = VisualMaterialCfg(
            uid="studio_wall_pad",
            base_color=[0.09, 0.13, 0.18, 1.0],
            roughness=0.55,
            metallic=0.02,
        )
        mat_studio_rail = VisualMaterialCfg(
            uid="studio_aqua_rail",
            base_color=[0.02, 0.62, 0.58, 1.0],
            roughness=0.28,
            metallic=0.05,
        )
        mat_studio_win = VisualMaterialCfg(
            uid="studio_frosted_window",
            base_color=[0.88, 0.94, 1.0, 1.0],
            emissive=[0.84, 0.92, 1.0],
            emissive_intensity=1.65,
            roughness=0.25,
        )
        mat_studio_slat = VisualMaterialCfg(
            uid="studio_wood_slat",
            base_color=[0.58, 0.35, 0.19, 1.0],
            roughness=0.42,
            metallic=0.0,
        )
        mat_studio_banner = VisualMaterialCfg(
            uid="studio_wall_branding",
            base_color=[1.0, 1.0, 1.0, 1.0],
            base_color_texture=tex["signage"]["studio_wall"],
            roughness=0.45,
        )
        mat_studio_ec = VisualMaterialCfg(
            uid="studio_ec_banner",
            base_color=[1.0, 1.0, 1.0, 1.0],
            base_color_texture=tex["signage"]["studio_ec"],
            roughness=0.42,
        )
        for sy_tag, sy in (("l", 1.0), ("r", -1.0)):
            # Lower acoustic dark-navy wall padding + aqua trim rail
            _add_vis(
                f"studio_lower_pad_{sy_tag}",
                (-2.1, sy * 9.55, 1.05),
                CubeCfg(size=[21.0, 0.18, 2.10], visual_material=mat_studio_pad),
            )
            _add_vis(
                f"studio_rail_{sy_tag}",
                (-2.1, sy * 9.42, 2.16),
                CubeCfg(size=[21.0, 0.08, 0.06], visual_material=mat_studio_rail),
            )
            # Vertical structural columns + tall frosted daylight studio windows + EmbodiChain signage
            for idx, wx in enumerate((-10.2, -5.8, -1.4, 3.0)):
                _add_vis(
                    f"studio_col_{sy_tag}_{idx}",
                    (wx - 2.15, sy * 9.38, 4.7),
                    CubeCfg(size=[0.16, 0.24, 6.8], visual_material=mat_steel),
                )
                for p_i in range(4):
                    _add_vis(
                        f"studio_win_{sy_tag}_{idx}_{p_i}",
                        (wx - 1.3 + p_i * 0.88, sy * 9.50, 5.45),
                        CubeCfg(
                            size=[0.78, 0.10, 3.15], visual_material=mat_studio_win
                        ),
                    )
                _add_vis(
                    f"studio_brand_{sy_tag}_{idx}",
                    (wx, sy * 9.40, 2.95),
                    CubeCfg(size=[0.06, 2.40, 0.62], visual_material=mat_studio_banner),
                    rot=(0.0, 0.0, 90.0 if sy > 0 else -90.0),
                )
        # Warm vertical cedar wood slats + EC end-wall banners behind baseline
        _add_vis(
            "studio_base_lower_pad",
            (7.85, 0.0, 1.12),
            CubeCfg(size=[0.28, 19.6, 2.24], visual_material=mat_studio_pad),
        )
        for idx, by in enumerate(np.linspace(-8.4, 8.4, 29)):
            _add_vis(
                f"studio_base_slat_{idx}",
                (7.92, float(by), 4.85),
                CubeCfg(size=[0.10, 0.22, 6.6], visual_material=mat_studio_slat),
            )
        for idx, by in enumerate((-5.4, -3.1, 3.1, 5.4)):
            _add_vis(
                f"studio_ec_base_{idx}",
                (7.72, float(by), 5.05),
                CubeCfg(size=[0.06, 1.55, 2.45], visual_material=mat_studio_ec),
            )
    else:
        # Courtside LED Ribbon Boards (all oriented so the proven upright -X face looks onto the court!)
        # Local -X rotated +90° around Z points -Y (into court from left sideline y=+6.65);
        # local -X rotated -90° around Z points +Y (into court from right sideline y=-6.65).
        _add_vis(
            "led_ribbon_side_l",
            (-3.2, 6.65, 0.46),
            CubeCfg(size=[0.14, 11.4, 0.88], visual_material=mat_ribbon),
            rot=(0.0, 0.0, 90.0),
        )
        _add_vis(
            "led_ribbon_side_r",
            (-3.2, -6.65, 0.46),
            CubeCfg(size=[0.14, 11.4, 0.88], visual_material=mat_ribbon),
            rot=(0.0, 0.0, -90.0),
        )
        _add_vis(
            "led_ribbon_base_l",
            (3.55, 3.65, 0.46),
            CubeCfg(size=[0.14, 4.4, 0.88], visual_material=mat_ribbon),
        )
        _add_vis(
            "led_ribbon_base_r",
            (3.55, -3.65, 0.46),
            CubeCfg(size=[0.14, 4.4, 0.88], visual_material=mat_ribbon),
        )

        # Tiered Stadium Bleachers along both sidelines + behind baseline (5 risers each)
        for tier in range(5):
            tz = 0.55 + tier * 0.55
            # Left & right sideline bleachers
            ty = 7.45 + tier * 0.68
            _add_vis(
                f"bleacher_l_{tier}",
                (-2.8, ty, tz * 0.5),
                CubeCfg(size=[15.0, 0.66, tz], visual_material=mat_bleacher),
            )
            _add_vis(
                f"bleacher_seat_l_{tier}",
                (-2.8, ty - 0.18, tz + 0.16),
                CubeCfg(size=[14.6, 0.28, 0.30], visual_material=mat_seat),
            )
            _add_vis(
                f"bleacher_r_{tier}",
                (-2.8, -ty, tz * 0.5),
                CubeCfg(size=[15.0, 0.66, tz], visual_material=mat_bleacher),
            )
            _add_vis(
                f"bleacher_seat_r_{tier}",
                (-2.8, -(ty - 0.18), tz + 0.16),
                CubeCfg(size=[14.6, 0.28, 0.30], visual_material=mat_seat),
            )
            # Subtle warm amber aisle step lights
            _add_vis(
                f"aisle_led_l_{tier}",
                (-2.8, ty - 0.34, tz - 0.02),
                CubeCfg(size=[0.55, 0.03, 0.04], visual_material=mat_aisle_glow),
            )
            _add_vis(
                f"aisle_led_r_{tier}",
                (-2.8, -(ty - 0.34), tz - 0.02),
                CubeCfg(size=[0.55, 0.03, 0.04], visual_material=mat_aisle_glow),
            )
            # Behind-baseline bleachers
            bx = 4.65 + tier * 0.72
            _add_vis(
                f"bleacher_b_{tier}",
                (bx, 0.0, tz * 0.5),
                CubeCfg(size=[0.70, 14.5, tz], visual_material=mat_bleacher),
            )
            _add_vis(
                f"bleacher_seat_b_{tier}",
                (bx - 0.18, 0.0, tz + 0.16),
                CubeCfg(size=[0.28, 14.0, 0.30], visual_material=mat_seat),
            )

    # Overhead Steel Roof Trusses + Glowing LED Light Banks (+ Suspended Jumbotron in arena theme)
    for idx, tx in enumerate((-7.5, -4.5, -1.5, 1.5)):
        _add_vis(
            f"roof_truss_{idx}",
            (tx, 0.0, 7.85),
            CubeCfg(size=[0.22, 20.5, 0.28], visual_material=mat_steel),
        )
    for idx, (lx, ly, lw, lh) in enumerate(
        (
            (-1.8, 0.0, 4.0, 1.6),
            (-3.8, 3.6, 3.6, 1.3),
            (-3.8, -3.6, 3.6, 1.3),
            (-6.2, 0.0, 4.0, 1.5),
        )
    ):
        _add_vis(
            f"led_fixture_frame_{idx}",
            (lx, ly, 7.42),
            CubeCfg(size=[lw + 0.18, lh + 0.18, 0.12], visual_material=mat_steel),
        )
        _add_vis(
            f"led_fixture_panel_{idx}",
            (lx, ly, 7.34),
            CubeCfg(size=[lw, lh, 0.03], visual_material=mat_led_light),
        )

    if not is_studio:
        # Center-hung Jumbotron high above half-court (visible in low-angle hero shots!)
        _add_vis(
            "jumbotron_body",
            (-7.6, 0.0, 6.2),
            CubeCfg(size=[1.4, 3.6, 1.85], visual_material=mat_pad),
        )
        _add_vis(
            "jumbotron_front",
            (-6.88, 0.0, 6.2),
            CubeCfg(size=[0.04, 3.4, 1.68], visual_material=mat_jumbo),
        )

        # Sideline Basketball Rack with 5 spare pebbled leather basketballs (grounded scale!)
        rack_x, rack_y = -0.9, -5.95
        _add_vis(
            "ball_rack_bar_top",
            (rack_x, rack_y, 0.72),
            CubeCfg(size=[1.45, 0.22, 0.035], visual_material=mat_steel),
        )
        _add_vis(
            "ball_rack_bar_bot",
            (rack_x, rack_y, 0.36),
            CubeCfg(size=[1.45, 0.22, 0.035], visual_material=mat_steel),
        )
        _add_vis(
            "ball_rack_leg_l",
            (rack_x - 0.68, rack_y, 0.42),
            CubeCfg(size=[0.045, 0.28, 0.84], visual_material=mat_steel),
        )
        _add_vis(
            "ball_rack_leg_r",
            (rack_x + 0.68, rack_y, 0.42),
            CubeCfg(size=[0.045, 0.28, 0.84], visual_material=mat_steel),
        )
        mat_spare_ball = build_basketball_material(
            uid="spare_rack_ball_mat", textures=tex
        )
        for k in range(5):
            bx_k = rack_x - 0.54 + k * 0.27
            _add_vis(
                f"rack_ball_{k}",
                (bx_k, rack_y, 0.86),
                SphereCfg(
                    radius=hoop.ball_radius,
                    resolution=24,
                    visual_material=mat_spare_ball,
                ),
                rot=(k * 35.0, k * 55.0, k * 25.0),
            )

    # ------------------------------------------------------------------
    # 4. Glowing Floor Shooting-Spot Markers (all 16 spots highlighted on hardwood!)
    # ------------------------------------------------------------------
    if spot_positions_xy:
        mat_spot_ring = VisualMaterialCfg(
            uid="nba_spot_marker_glow",
            base_color=[0.12, 0.88, 1.0, 1.0],
            emissive=[0.08, 0.82, 1.0],
            emissive_intensity=0.85,
            roughness=0.25,
        )
        for i, (sx, sy) in enumerate(spot_positions_xy):
            _add_vis(
                f"spot_marker_{i}",
                (sx, sy, 0.0055),
                CylinderCfg(
                    radius=0.14, half_height=0.0015, visual_material=mat_spot_ring
                ),
            )

    return visuals
