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
"""Procedural 5-Level Curriculum Rough Heightfield Terrain & GPU Height Scanner.

Generates a deterministic 5-zone curriculum terrain mesh (``120 m x 24 m``,
resolution ``0.25 m``) converted natively by DexSim's ``NewtonCollisionDesc``
into a MuJoCo ``mjGEOM_HFIELD`` (differentiable via DexSim differentiable
``hfield_contact_mode='manifold'``).

The observation sampler interpolates the compiled heightfield grid. Contact
resolution on the triangulated surface may give a different height.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import mujoco
import numpy as np
import torch

TERRAIN_NUM_LEVELS: int = 5
TERRAIN_ZONE_SIZE: float = 24.0
TERRAIN_HALF_X: float = 60.0  # 5 zones * 24 m = 120 m -> [-60, +60]
TERRAIN_HALF_Y: float = 12.0  # 24 m wide -> [-12, +12]
TERRAIN_RES: float = 0.25
# Center X coordinate of difficulty level k in {0, 1, 2, 3, 4}
TERRAIN_ZONE_CENTERS_X: tuple[float, ...] = (-48.0, -24.0, 0.0, 24.0, 48.0)


def _eval_curriculum_height(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Deterministic 5-level rough terrain elevation in meters.

    Levels (each 24 m x 24 m with a smooth 0.75 m spawn pad at center):
      - L0 (x=-48): micro-rough ripples (+-0.015 m)
      - L1 (x=-24): gentle slopes & undulations (+-0.035 m)
      - L2 (x=  0): moderate rough bumps & slopes (+-0.060 m)
      - L3 (x=+24): rough undulations + quantized low steps (+-0.085 m)
      - L4 (x=+48): steep rough + stepped terraces (+-0.115 m)
    """
    z = np.zeros_like(x, dtype=np.float64)
    # Multi-frequency pseudo-random trigonometric roughness (zero external RNG drift)
    base_wave = (
        0.48 * np.sin(0.85 * x + 0.30) * np.cos(0.90 * y - 0.20)
        + 0.32 * np.sin(1.90 * x - 1.35 * y + 0.70)
        + 0.20 * np.cos(3.10 * x + 2.65 * y - 0.40)
    )
    # Smooth radial terrace / step profile per zone
    for lvl, cx in enumerate(TERRAIN_ZONE_CENTERS_X):
        in_zone = (x >= cx - 0.5 * TERRAIN_ZONE_SIZE) & (
            x
            <= cx
            + 0.5 * TERRAIN_ZONE_SIZE
            + (1e-6 if lvl == TERRAIN_NUM_LEVELS - 1 else 0.0)
        )
        lx = x - cx
        ly = y
        rad = np.sqrt(lx * lx + ly * ly)
        # Smoothly zero elevation near spawn center (r < 0.75 m) so spawn never clips risers
        pad_blend = np.clip((rad - 0.60) / 0.80, 0.0, 1.0)
        # Smooth taper near zone boundaries (|lx| > 11.2 m) to avoid vertical cliffs between zones
        edge_blend = np.clip((0.5 * TERRAIN_ZONE_SIZE - np.abs(lx)) / 0.80, 0.0, 1.0)
        mask_w = pad_blend * edge_blend

        if lvl == 0:
            h = 0.015 * base_wave
        elif lvl == 1:
            h = 0.035 * base_wave
        elif lvl == 2:
            slope = 0.025 * np.sin(0.35 * lx) * np.cos(0.30 * ly)
            h = 0.045 * base_wave + slope
        elif lvl == 3:
            # Quantized 4.0 cm terrace rings + rough texture (smoothly stepped)
            raw_step = 0.040 * np.round(np.sin(0.55 * lx) + 0.5 * np.cos(0.55 * ly))
            h = 0.040 * base_wave + raw_step
        else:
            # Hard rough + 5.5 cm terrace rings
            raw_step = 0.055 * np.round(np.sin(0.65 * lx) + 0.55 * np.cos(0.60 * ly))
            h = 0.055 * base_wave + raw_step

        z = np.where(in_zone, mask_w * h, z)
    return z.astype(np.float32)


def ensure_curriculum_hfield_obj(cache_dir: str | Path | None = None) -> Path:
    """Create (if missing) and return the cached 5-level rough terrain OBJ path."""
    if cache_dir is None:
        base = Path(
            os.environ.get("DIFF_LOCO_TERRAIN_DIR", "outputs/diff_locomotion/terrains")
        )
    else:
        base = Path(cache_dir)
    base.mkdir(parents=True, exist_ok=True)
    obj_path = base / "rough_curriculum_5lvl_v1.obj"
    if obj_path.exists() and obj_path.stat().st_size > 100_000:
        return obj_path

    nx = int(round(2.0 * TERRAIN_HALF_X / TERRAIN_RES)) + 1  # 481
    ny = int(round(2.0 * TERRAIN_HALF_Y / TERRAIN_RES)) + 1  # 97
    xs = np.linspace(-TERRAIN_HALF_X, TERRAIN_HALF_X, nx, dtype=np.float32)
    ys = np.linspace(-TERRAIN_HALF_Y, TERRAIN_HALF_Y, ny, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    zz = _eval_curriculum_height(xx, yy)

    verts = np.stack((xx, yy, zz), axis=-1).reshape(-1, 3)
    i_idx = np.arange(nx - 1, dtype=np.int32)[:, None]
    j_idx = np.arange(ny - 1, dtype=np.int32)[None, :]
    v00 = (i_idx * ny + j_idx + 1).reshape(-1)
    v10 = ((i_idx + 1) * ny + j_idx + 1).reshape(-1)
    v01 = (i_idx * ny + (j_idx + 1) + 1).reshape(-1)
    v11 = ((i_idx + 1) * ny + (j_idx + 1) + 1).reshape(-1)

    # Concurrent workers may build the same terrain on the first launch.
    # Publish only a closed file and clean up this worker's temporary path.
    tmp = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=base,
        prefix=obj_path.name + ".",
        suffix=".tmp",
        delete=False,
    )
    tmp_path = Path(tmp.name)
    try:
        with tmp as f:
            f.write(
                "# DexSim MuJoCo differentiable 5-level curriculum rough heightfield terrain\n"
            )
            for vx, vy, vz in verts:
                f.write(f"v {vx:.5f} {vy:.5f} {vz:.5f}\n")
            for a, b, c, d in zip(v00, v10, v11, v01):
                f.write(f"f {a} {b} {c}\n")
                f.write(f"f {a} {c} {d}\n")
        tmp_path.replace(obj_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return obj_path


class MuJoCoHeightfieldMap:
    """Differentiable GPU terrain elevation lookup directly from compiled ``MjModel``."""

    def __init__(
        self,
        heights_rc: torch.Tensor,
        *,
        origin_xy: tuple[float, float],
        half_xy: tuple[float, float],
    ) -> None:
        self.heights_rc = heights_rc  # (nrow, ncol) float32 on device
        self.nrow = int(heights_rc.shape[0])
        self.ncol = int(heights_rc.shape[1])
        self.ox = float(origin_xy[0])
        self.oy = float(origin_xy[1])
        self.rx = float(half_xy[0])
        self.ry = float(half_xy[1])
        self.flat_heights = heights_rc.reshape(-1)

    @classmethod
    def from_mj_model(
        cls, mj_model: mujoco.MjModel, device: torch.device
    ) -> MuJoCoHeightfieldMap:
        hf_gids = [
            g
            for g in range(mj_model.ngeom)
            if int(mj_model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_HFIELD)
        ]
        if not hf_gids:
            raise RuntimeError("No mjGEOM_HFIELD found in compiled MjModel.")
        gid = hf_gids[0]
        hf_id = int(mj_model.geom_dataid[gid])
        nrow = int(mj_model.hfield_nrow[hf_id])
        ncol = int(mj_model.hfield_ncol[hf_id])
        adr = int(mj_model.hfield_adr[hf_id])
        rx, ry, ztop, _zbase = [float(v) for v in mj_model.hfield_size[hf_id]]
        gpos = mj_model.geom_pos[gid]
        data = np.asarray(
            mj_model.hfield_data[adr : adr + nrow * ncol], dtype=np.float32
        ).reshape(nrow, ncol)
        heights_world = float(gpos[2]) + data * ztop
        return cls(
            torch.as_tensor(heights_world, dtype=torch.float32, device=device),
            origin_xy=(float(gpos[0]), float(gpos[1])),
            half_xy=(rx, ry),
        )

    def query_height(self, xy: torch.Tensor) -> torch.Tensor:
        """Bilinear differentiable terrain elevation ``z(x, y)`` for shape ``(..., 2)``."""
        # Sanitize NaN/Inf before clamp/indexing so diverging rows never trigger
        # out-of-bounds CUDA device-side asserts in flat_heights lookup.
        x = torch.nan_to_num(
            xy[..., 0], nan=self.ox, posinf=self.ox + self.rx, neginf=self.ox - self.rx
        )
        y = torch.nan_to_num(
            xy[..., 1], nan=self.oy, posinf=self.oy + self.ry, neginf=self.oy - self.ry
        )
        u = ((x - (self.ox - self.rx)) / (2.0 * self.rx)) * float(self.ncol - 1)
        v = ((y - (self.oy - self.ry)) / (2.0 * self.ry)) * float(self.nrow - 1)
        u = u.clamp(0.0, float(self.ncol - 1) - 1e-4)
        v = v.clamp(0.0, float(self.nrow - 1) - 1e-4)

        c0 = u.floor().to(torch.long).clamp(0, self.ncol - 1)
        r0 = v.floor().to(torch.long).clamp(0, self.nrow - 1)
        c1 = (c0 + 1).clamp(max=self.ncol - 1)
        r1 = (r0 + 1).clamp(max=self.nrow - 1)

        du = u - c0.float()
        dv = v - r0.float()

        h00 = self.flat_heights[r0 * self.ncol + c0]
        h01 = self.flat_heights[r0 * self.ncol + c1]
        h10 = self.flat_heights[r1 * self.ncol + c0]
        h11 = self.flat_heights[r1 * self.ncol + c1]

        return (1.0 - dv) * ((1.0 - du) * h00 + du * h01) + dv * (
            (1.0 - du) * h10 + du * h11
        )

    def height_scan(
        self,
        base_pos: torch.Tensor,
        yaw: torch.Tensor,
        offsets_local: torch.Tensor,
    ) -> torch.Tensor:
        """Compute Isaac-Lab-style yaw-aligned height scan ``(base_z - h - 0.5).clamp(-1, 1)``."""
        cy = torch.cos(yaw).unsqueeze(-1)  # (B, 1)
        sy = torch.sin(yaw).unsqueeze(-1)
        ox = offsets_local[:, 0].unsqueeze(0)  # (1, P)
        oy = offsets_local[:, 1].unsqueeze(0)
        wx = base_pos[:, 0:1] + cy * ox - sy * oy
        wy = base_pos[:, 1:2] + sy * ox + cy * oy
        h = self.query_height(torch.stack((wx, wy), dim=-1))  # (B, P)
        return (base_pos[:, 2:3] - h - 0.5).clamp(-1.0, 1.0)
