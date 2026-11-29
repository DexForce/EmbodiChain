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

"""Render an offline side-by-side MP4 from recorded physics trajectories."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

# Positions and dimensions below describe the static fixtures in the upstream examples.
CASES = [
    ("01_drop_box", "01_drop_box", "01_drop_box", "Box drop", (0.0, 0.0, 0.46), 280),
    (
        "02_gripper_lift",
        "02_gripper_lift",
        "02_gripper_lift",
        "Gripper lift and hold",
        (0, 0, 0.10),
        1280,
    ),
    (
        "cloth_on_ball",
        "04_cloth_on_ball",
        "cloth",
        "Cloth draped over a sphere",
        (0, 0, 0.40),
        455,
    ),
    (
        "cloth_and_rigid",
        "10_cloth_and_rigid",
        "sheet",
        "Ball dropped onto a cloth-covered table",
        (0, 0, 0.29),
        550,
    ),
    (
        "soft_fluid_cup",
        "soft_fluid_cup",
        "water",
        "Water at rest in a cup",
        (0, 0, 0.044),
        3050,
    ),
    ("tilt_pour", "06_tilt_pour", "water", "Tilt pour", (-0.018, 0, 0.105), 1500),
]
HORIZ = np.array([0.86, -0.51, 0.0])
EYE = np.array([0.51, 0.86, 0.55])
EYE /= np.linalg.norm(EYE)
UP = np.cross(HORIZ, EYE)
BOX_FACES = np.array(
    [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
)


def panel(case, data, source, t):
    key, _, obj, _, focus, scale = case
    times = data["t"] - data["t"][0]
    idx = int(np.argmin(abs(times - t)))
    img = np.full((385, 602, 3), (245, 247, 245), np.uint8)
    polygons = []

    def project(q):
        rel = np.asarray(q) - focus
        return (
            np.stack([301 + scale * (rel @ HORIZ), 190 - scale * (rel @ UP)], axis=-1)
            .round()
            .astype(np.int32)
        )

    def mesh(v, faces, color, wire=False):
        v = np.asarray(v)
        for j, face in enumerate(faces):
            tri = v[face]
            n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            light = 0.70 + 0.30 * abs(n @ np.array([-0.18, 0.32, 0.93])) / max(
                np.linalg.norm(n), 1e-10
            )
            rgb = np.asarray(color(j) if callable(color) else color)
            polygons.append(
                (
                    float(tri.mean(0) @ EYE),
                    project(tri),
                    tuple(int(c) for c in np.clip(rgb * light, 0, 255)),
                    wire,
                    tri @ EYE,
                )
            )

    def box(pos, size, c, quat=None):
        v = (
            np.array(
                [
                    [x, y, z]
                    for x in (-0.5, 0.5)
                    for y in (-0.5, 0.5)
                    for z in (-0.5, 0.5)
                ]
            )
            * size
        )
        if quat is not None:
            v = Rotation.from_quat(quat).apply(v)
        mesh(v + pos, BOX_FACES, c)

    def sphere(pos, r):
        lon = np.linspace(0, 2 * np.pi, 19)
        lat = np.linspace(-np.pi / 2, np.pi / 2, 13)
        v = (
            np.array(
                [
                    [
                        r * np.cos(b) * np.cos(a),
                        r * np.cos(b) * np.sin(a),
                        r * np.sin(b),
                    ]
                    for b in lat
                    for a in lon
                ]
            )
            + pos
        )
        ids = np.arange(len(v)).reshape(len(lat), len(lon))
        f = np.stack(
            (ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]), axis=-1
        ).reshape(-1, 4)
        mesh(v, f, (225, 150, 62))

    def line(q, c=(126, 143, 148), width=1):
        cv2.polylines(img, [project(q)], False, c, width, cv2.LINE_AA)

    def cup(cx, r, depth, floor):
        theta = np.linspace(0, 2 * np.pi, 80)
        for z in (floor, depth):
            line(
                np.stack(
                    [cx + r * np.cos(theta), r * np.sin(theta), np.full(80, z)], axis=1
                )
            )
        for a in (0.54, 3.68):
            line(
                [
                    [cx + r * np.cos(a), r * np.sin(a), floor],
                    [cx + r * np.cos(a), r * np.sin(a), depth],
                ]
            )

    def position(name):
        field = name + ".pos" if name + ".pos" in data else name
        return data[field][idx].reshape(-1)[:3]

    if key == "01_drop_box":
        box([0, 0, 0.35], [0.8, 0.8, 0.7], (209, 213, 199))
        q = data["box.quat_wxyz"][idx].reshape(4)
        box(position("box"), [0.08] * 3, (222, 138, 52), q[[1, 2, 3, 0]])
    elif key == "02_gripper_lift":
        # The gripper has only prismatic joints.
        left = position("gripper/finger_left" if source == "ref" else "finger_left")
        right = position("gripper/finger_right" if source == "ref" else "finger_right")
        box([0, 0, -0.006], [0.20, 0.24, 0.012], (210, 216, 208))
        box((left + right) / 2 + [0, 0, 0.04], [0.08, 0.12, 0.02], (94, 122, 141))
        for point in (left, right):
            box(point, [0.024, 0.01, 0.05], (119, 151, 166))
        box(position("cube"), [0.06] * 3, (229, 139, 46))
    elif obj in ("cloth", "sheet"):
        if obj == "cloth":
            sphere([0, 0, 0.4], 0.2)
        else:
            box([0, 0, 0.15], [0.4, 0.4, 0.3], (206, 208, 188))
            sphere(position("ball"), 0.03)
        pts = data[obj + ".points"][idx]
        faces = data["faces"]
        mesh(
            pts,
            faces,
            lambda j: (47, 165, 166) if (j // 2) % 5 else (75, 188, 186),
            True,
        )
    else:
        if key == "soft_fluid_cup":
            cup(0, 0.04, 0.091, 0.0)
        else:
            cup(0.009, 0.035, 0.064, 0.004)
            pivot = np.array([-0.031, 0, 0.174])
            rot = Rotation.from_rotvec([0, np.radians(min(90, 40 * t)), 0])
            v = np.array(
                [
                    [x, y, z]
                    for x in (-0.089, -0.031)
                    for y in (-0.029, 0.029)
                    for z in (0.12, 0.174)
                ]
            )
            v = rot.apply(v - pivot) + pivot
            for f in BOX_FACES:
                line(v[np.r_[f, f[0]]], (155, 118, 90))
        pts = data["water.points"][idx]
        ix = np.argsort(pts @ EYE)
        pixels = project(pts[ix])
        depth = pts[ix] @ EYE
        c = (depth - depth.min()) / max(0.001, np.ptp(depth))
        for (x, y), alpha in zip(pixels, c):
            cv2.circle(
                img,
                (int(x), int(y)),
                max(2, round(0.00155 * scale)),
                (int(29 + 65 * alpha), int(127 + 57 * alpha), int(175 + 49 * alpha)),
                -1,
                cv2.LINE_AA,
            )
    if obj == "cloth":
        # Interleave the two surfaces per pixel: sorting entire triangles by
        # centroid can put the sphere in front of a drape that clears it.
        depth_buffer = np.full(img.shape[:2], -np.inf)
        for _, poly, c, _, depths in polygons:
            for k in range(1, len(poly) - 1):
                ij = [0, k, k + 1]
                pts = poly[ij]
                x0, y0 = np.maximum(pts.min(axis=0), [0, 0])
                x1, y1 = np.minimum(
                    pts.max(axis=0), [img.shape[1] - 1, img.shape[0] - 1]
                )
                if x1 < x0 or y1 < y0:
                    continue
                x, y = pts.T
                denom = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
                if not denom:
                    continue
                yy, xx = np.ogrid[y0 : y1 + 1, x0 : x1 + 1]
                w0 = ((y[1] - y[2]) * (xx - x[2]) + (x[2] - x[1]) * (yy - y[2])) / denom
                w1 = ((y[2] - y[0]) * (xx - x[2]) + (x[0] - x[2]) * (yy - y[2])) / denom
                w2 = 1 - w0 - w1
                d = w0 * depths[0] + w1 * depths[k] + w2 * depths[k + 1]
                db = depth_buffer[y0 : y1 + 1, x0 : x1 + 1]
                visible = (w0 >= -1e-8) & (w1 >= -1e-8) & (w2 >= -1e-8) & (d > db)
                img[y0 : y1 + 1, x0 : x1 + 1][visible] = c
                db[visible] = d[visible]
        return img
    for _, pts, c, wire, _ in sorted(polygons, key=lambda x: x[0]):
        cv2.fillConvexPoly(img, pts, c, cv2.LINE_AA)
        if wire:
            cv2.polylines(
                img, [pts], True, tuple(int(i * 0.85) for i in c), 1, cv2.LINE_AA
            )
    return img


def render(results: Path, reference: Path, out: Path) -> None:
    """Encode six pairs of scenes with a common simulation-time cursor."""
    fontroot = Path("/usr/share/fonts/truetype/dejavu")

    def font(size, bold=False):
        return ImageFont.truetype(
            str(fontroot / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")),
            size,
        )

    title, body, small = font(37, True), font(22), font(17)
    out.parent.mkdir(parents=True, exist_ok=True)
    pipe = subprocess.Popen(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1280x720",
            "-r",
            "24",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "19",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for case in CASES:
            name, ref, obj, caption, _, _ = case
            with (
                np.load(results / name / "traj.npz") as rec,
                np.load(next((reference / ref).glob("*.npz"))) as original,
            ):
                ec = {k: rec[k] for k in rec.files}
                up = {k: original[k] for k in original.files}
            duration = float(ec["t"][-1] - ec["t"][0])

            def metric(d):
                if obj == "01_drop_box":
                    return f'Final box height  {d["box.pos"][-1].ravel()[2]:.5f} m'
                if obj == "02_gripper_lift":
                    v = d["cube"] if "cube" in d else d["cube.pos"][:, 0]
                    return f"Cube lift  {(v[-1,2]-v[0,2])*1000:.2f} mm"
                if obj == "cloth":
                    return f'Final cloth crest  {d["cloth.points"][-1,:,2].max():.5f} m'
                if obj == "sheet":
                    return f'Final ball height  {d["ball.pos"][-1].ravel()[2]:.5f} m'
                p = d["water.points"][-1]
                inside = (
                    (np.hypot(p[:, 0], p[:, 1]) < 0.0388) & (p[:, 2] > 0.0015)
                    if name == "soft_fluid_cup"
                    else (np.hypot(p[:, 0] - 0.009, p[:, 1]) < 0.035)
                    & (p[:, 2] < 0.064)
                )
                return f"Particles in cup  {inside.mean()*100:.1f}%"

            base = Image.new("RGB", (1280, 720), (247, 248, 244))
            draw = ImageDraw.Draw(base)
            draw.text(
                (32, 16), "EMBODICHAIN  /  ALLOY", font=small, fill=(40, 100, 101)
            )
            draw.text((32, 50), caption, font=title, fill=(28, 44, 53))
            for x, lab, data in [
                (32, "EmbodiChain · in-process provider", ec),
                (646, "Alloy · upstream baseline", up),
            ]:
                draw.text((x, 121), lab, font=body, fill=(30, 57, 69))
                draw.text((x, 575), metric(data), font=body, fill=(28, 66, 80))
            draw.text(
                (32, 663),
                "Recorded trajectories  ·  Shared view and scale  ·  Time relative to the first sample",
                font=small,
                fill=(88, 103, 111),
            )
            for j in range(96):
                t = duration * min(j / 76, 1)
                im = base.copy()
                im.paste(Image.fromarray(panel(case, ec, "ec", t)), (32, 170))
                im.paste(Image.fromarray(panel(case, up, "ref", t)), (646, 170))
                dr = ImageDraw.Draw(im)
                dr.text(
                    (1010, 68),
                    f"t = {t:.2f} / {duration:.2f} s",
                    font=small,
                    fill=(66, 85, 90),
                )
                dr.line((32, 634, 1248, 634), fill=(217, 224, 220), width=3)
                dr.line(
                    (32, 634, 32 + 1216 * t / duration, 634),
                    fill=(35, 142, 147),
                    width=3,
                )
                pipe.stdin.write(im.tobytes())
    finally:
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("results", "reference", "out"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    render(args.results, args.reference, args.out)
