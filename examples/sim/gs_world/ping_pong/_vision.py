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

"""Stereo observations for the Office ball estimator."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from dexsim.scene import Scene

import cv2
import numpy as np
import torch
from dexsim.spawn import GaussianSplatDesc

from embodichain.lab.gs_world import PinholeViews, Renderer, StateFrame
from embodichain.lab.gs_world.gaussian import GaussianRenderer
from embodichain.lab.gs_world.gaussian_types import (
    GaussianImages,
    GaussianPointValues,
    GaussianRenderState,
    GaussianViews,
    GaussianVisual,
)


def bind_sphere_fit(scene: Scene, out: Path) -> SphereFit:
    """Bind two appearances of a Gaussian sphere to the same native camera group."""

    n = 520
    u = np.arange(n) + 0.5
    z = 1 - 2 * u / n
    phi = np.pi * (3 - np.sqrt(5)) * u
    rho = np.sqrt(1 - z * z)
    a = np.zeros((n, 14), np.float32)
    a[:, :3] = 0.019 * np.stack((rho * np.cos(phi), rho * np.sin(phi), z), -1)
    a[:, 6] = 2.6
    a[:, 7:10] = np.log(0.0019)
    a[:, 10] = 1
    props = "x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split()
    path = out / "ball-proxy.ply"
    path.write_bytes(
        (
            f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n"
            + "".join("property float " + p + "\n" for p in props)
            + "end_header\n"
        ).encode()
        + a.tobytes()
    )
    m = np.eye(4, dtype=np.float32)
    m[:3, 3] = [4, 4, -2]
    sphere = scene.add_gaussian_splat(
        GaussianSplatDesc("tracked_sphere", str(path), pose=m)
    )
    renderer = GaussianRenderer(
        scene.bind_gaussian_capture([sphere]), arena_names=(sphere.arena_name,)
    )
    appearances = tuple(
        GaussianPointValues(
            sh=torch.full((n, 1, 3), (v - 0.5) / 0.28209479, device="cuda")
        )
        for v in (0.85, 0.15)
    )
    return SphereFit(renderer, renderer.layout.visuals[0], appearances)


class Detection(NamedTuple):
    centre: np.ndarray
    ray: np.ndarray
    area: int
    mask: np.ndarray
    crop: tuple[int, int]


def _detect(img: np.ndarray, C: np.ndarray, focal: float) -> list[Detection]:
    r, g, b = img.astype(float).transpose(2, 0, 1)
    mask = ((r > 28) & (g < 0.44 * r) & (b > 0.55 * r) & (b < 4 * r)).astype("uint8")
    n, labels, stats, centres = cv2.connectedComponentsWithStats(mask)
    detections = []
    for j in range(1, n):
        x, y, w, h, area = stats[j]
        if not (
            12 <= area <= 5000
            and 0.45 < w / h < 2.2
            and 3 < x
            and 3 < y
            and x + w < 957
            and y + h < 537
        ):
            continue
        uv = centres[j]
        x0, y0 = np.maximum(0, np.minimum([880, 460], np.rint(uv).astype(int) - 40))
        if max(w, h) > 72:
            continue
        direction = (
            C[:3, :3] @ np.r_[(uv[0] - 480) / focal, -(uv[1] - 270) / focal, -1.0]
        )
        detections.append(
            Detection(
                uv,
                direction / np.linalg.norm(direction),
                area,
                labels[y0 : y0 + 80, x0 : x0 + 80] == j,
                (x0, y0),
            )
        )
    return detections


class SphereFit:
    """Two-view triangulation followed by a joint differentiable silhouette fit."""

    def __init__(
        self,
        renderer: Renderer[GaussianRenderState, GaussianViews, GaussianImages],
        visual: GaussianVisual,
        appearances: Sequence[GaussianPointValues],
    ) -> None:
        self.renderer = renderer
        self.visual = visual
        self.appearances = tuple(appearances)

    def measure(
        self,
        imgs: np.ndarray,
        poses: Sequence[np.ndarray],
        focals: Sequence[float],
        offset: np.ndarray,
        frame_id: int,
        control_tick: int,
    ) -> dict | None:
        features = [
            _detect(img, pose, focal) for img, pose, focal in zip(imgs, poses, focals)
        ]
        origins = np.array([m[:3, 3] for m in poses])
        # Positive-depth ray pair, constrained only by epipolar agreement and physical ball diameter.
        best = None
        for a in features[0]:
            for b in features[1]:
                rays = np.stack([a.ray, b.ray])
                if np.linalg.norm(np.cross(*rays)) < 0.09:
                    continue
                ts = np.linalg.lstsq(
                    np.stack((rays[0], -rays[1]), axis=1),
                    origins[1] - origins[0],
                    rcond=None,
                )[0]
                if min(ts) < 0.06:
                    continue
                raypts = origins + rays * ts[:, None]
                gap = np.linalg.norm(raypts[0] - raypts[1])
                if gap > 0.04:
                    continue
                xyz = raypts.mean(axis=0)
                depth = np.array([-((xyz - m[:3, 3]) @ m[:3, 2]) for m in poses])
                expected = np.pi * (np.array(focals) * 0.02 / depth) ** 2
                area_ratio = np.array([a.area, b.area]) / expected
                if np.any((area_ratio < 0.15) | (area_ratio > 2.5)):
                    continue
                score = gap + 0.003 * np.abs(np.log(area_ratio)).sum()
                if best is None or score < best[0]:
                    best = (score, xyz, a, b, gap)
        if best is None:
            return None
        _, point, a, b, gap = best

        def mat(s):
            return torch.as_tensor(np.array(s), device="cuda", dtype=torch.float32)

        K = mat(
            [
                [[f, 0, 480 - det.crop[0]], [0, f, 270 - det.crop[1]], [0, 0, 1]]
                for det, f in zip((a, b), focals)
            ]
        )
        W = mat([np.diag([1, -1, -1, 1]) @ np.linalg.inv(m) for m in poses])
        cam = GaussianViews(
            PinholeViews(K, W, 80, 80, near=0.01, far=30.0, view_ids=("main", "wrist")),
            (0, 0),
        )
        target = mat([a.mask, b.mask])
        seed = mat(point)
        var = torch.zeros_like(seed, requires_grad=True)
        opt = torch.optim.LBFGS(
            [var], lr=0.8, max_iter=4, line_search_fn="strong_wolfe"
        )

        def closure():
            opt.zero_grad()
            T = torch.eye(4, device="cuda")
            T[:3, 3] = seed + 0.008 * var.tanh()
            view = StateFrame("sensor-fit", frame_id, control_tick / 60, T[None])
            bright, dark = [
                self.renderer.render(
                    view.with_value(
                        GaussianRenderState(view.value, {self.visual: attrs})
                    ),
                    cam,
                    ("rgb",),
                ).value["rgb"]
                for attrs in self.appearances
            ]
            masks = (bright[:, :, :, 0] - dark[:, :, :, 0]) / 0.7
            loss = ((masks - target).square().sum((1, 2)) / target.sum((1, 2))).mean()
            loss.backward()
            return loss

        opt.step(closure)
        xyz = (seed + 0.008 * var.tanh()).detach().cpu().numpy()
        return dict(
            xyz=(xyz - offset).tolist(),
            triangulated=(point - offset).tolist(),
            ray_gap_mm=float(gap * 1000),
            pixels=[int(a.area), int(b.area)],
            centres=[a.centre.tolist(), b.centre.tolist()],
            native_frame=frame_id,
        )
