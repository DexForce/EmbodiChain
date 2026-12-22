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

"""Encode measured tutorial frames with their synchronized physics readings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

__all__ = ["encode"]

# Output stem, caption and poster step for each experiment.
_RECORDINGS = {
    1: ("scene", "Free fall", 14),
    2: ("objects", "Sliding and rolling", 38),
    3: ("states", "Launch and reset", 7),
    4: ("parallel", "Four independent arenas", 10),
    5: ("joints", "Passive hinge and driven robot", 17),
    6: ("cloth_contact", "A rigid ball meets a flexible sheet", 28),
    "cha": ("multiphysics", "DexUniCHA cloth and gel", 74),
}
_INK = "#0d2034"
_PAPER = "#f6f9fc"
_TEAL = "#59ded0"
_MUTED = "#b6c8dd"


@lru_cache
def _font(size: int, bold: bool) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def _annotate(
    lesson: int | str, rgb: np.ndarray, rows: np.ndarray, i: int
) -> np.ndarray:
    """Keep one native exposure per physics step, including post-reset frames."""
    canvas = Image.new("RGB", (1280, 720), _INK)
    canvas.paste(Image.fromarray(rgb), (0, 80))
    draw = ImageDraw.Draw(canvas)
    step = int(rows[i, 0])
    reset = i > step

    def label(
        x: int,
        y: int,
        txt: str,
        size: int = 26,
        color: str = _PAPER,
        *,
        bold: bool = False,
        anchor: str = "lm",
    ) -> None:
        draw.text((x, y), txt, font=_font(size, bold), fill=color, anchor=anchor)

    if lesson == "cha":
        label(20, 39, "ADV", 26, _TEAL, bold=True)
    else:
        label(32, 39, f"0{lesson}", 31, _TEAL, bold=True)
    draw.line((95, 22, 95, 58), fill="#526679", width=2)
    label(122, 39, _RECORDINGS[lesson][1], 32, bold=True)
    label(953, 40, f"STEP  {step:03d}", 23, _MUTED, bold=True, anchor="rm")
    rate = 60 if lesson == "cha" else 100
    label(1246, 40, f"{step / rate:.3f} s", 30, anchor="rm")
    if lesson == 1:
        z = rows[i, 1]
        draw.rounded_rectangle((922, 143, 1226, 365), radius=14, fill=_INK)
        label(946, 177, "CUBE CENTRE", 19, _MUTED, bold=True)
        label(946, 224, f"{z:.3f} m", 36, _TEAL, bold=True)
        # Keep the time axis fixed through the last measured step.
        points = [
            (948 + 250 * t / rows[-1, 0], 333 - (h - 0.4) * 318)
            for t, h in rows[: i + 1]
        ]
        draw.line((948, 325, 1198, 325), fill="#6f8192", width=2)
        draw.line(points, fill=_TEAL, width=4)
        x, y = points[-1]
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=_PAPER)
        if step == 0:
            caption = f"Release from {z:.3f} m"
        elif z > 0.426:
            caption = "Falling"
        elif abs(z - 0.425) > 0.0001:
            caption = "Contact"
        else:
            caption = "Resting on the table"
        label(32, 679, caption, bold=True)
        label(
            1246,
            679,
            "Surface 0.400 m   +   Half side 0.025 m",
            24,
            _MUTED,
            anchor="rm",
        )
    elif lesson == 2:
        for j, (name, c, y) in enumerate(
            [
                ("Smooth cube", _TEAL, 534),
                ("Rough cube", "#ff916f", 350),
                ("Ball", "#ffcf5a", 194),
            ]
        ):
            x = rows[i, j + 1]
            draw.rounded_rectangle((35, y - 36, 331, y + 36), radius=12, fill=_INK)
            label(57, y, name, 26, c, bold=True)
            draw.rounded_rectangle((965, y - 36, 1238, y + 36), radius=12, fill=_INK)
            label(1100, y - 3, f"{x:.3f} m", 28, bold=True, anchor="mm")
            draw.line((986, y + 23, 1215, y + 23), fill="#354c60", width=5)
            draw.line(
                (986, y + 23, 986 + round(229 * x / 0.30), y + 23), fill=c, width=5
            )
        label(32, 679, "Distance along X", bold=True)
        label(
            1246,
            679,
            "Same mass  0.10 kg     /     Initial speed  0.8 m/s",
            24,
            _MUTED,
            anchor="rm",
        )
    elif lesson == 3:
        x, _, z, vx, _, vz = rows[i, 1:]
        draw.rounded_rectangle((937, 145, 1236, 412), radius=16, fill=_INK)
        label(959, 183, "DISPLACEMENT", 20, _MUTED, bold=True)
        label(959, 231, f"{1000*(x-rows[0,1]):+.0f} mm", 36, _TEAL, bold=True)
        label(959, 300, "HEIGHT", 20, _MUTED, bold=True)
        label(959, 348, f"{z:.3f} m", 35, bold=True)
        label(
            32,
            679,
            "State restored" if reset else "In flight" if step else "Set velocity",
            color=_TEAL if reset else _PAPER,
            bold=True,
        )
        label(1246, 679, f"vx   {vx:+.3f} m/s      vz   {vz:+.3f} m/s", 25, anchor="rm")
    elif lesson == 4:
        for j, c in enumerate(["#52decf", "#79baff", "#d4a6ff", "#ff986d"]):
            x = 320 * j
            changed = reset and j in (1, 3)
            draw.line((x, 80, x + 320, 80), fill=c, width=7)
            if x:
                draw.line((x, 81, x, 638), fill=_INK, width=4)
            draw.rounded_rectangle((x + 15, 97, x + 101, 139), radius=8, fill=_INK)
            label(x + 58, 118, f"A{j}", 22, c, bold=True, anchor="mm")
            if changed:
                draw.rectangle((x + 4, 87, x + 316, 637), outline=c, width=6)
                draw.rounded_rectangle(
                    (x + 76, 173, x + 244, 222), radius=10, fill=_INK
                )
                label(x + 160, 197, "RESET", 24, c, bold=True, anchor="mm")
            label(x + 160, 679, f"{rows[i,j+1]:.3f} m", 29, c, bold=True, anchor="mm")
    elif lesson == 5:
        draw.line((640, 80, 640, 640), fill=_INK, width=3)
        for x, title, reading, color in [
            (320, "PASSIVE HINGE", rows[i, 1], _TEAL),
            (960, "DRIVEN ROBOT", rows[i, 2], "#ff9973"),
        ]:
            draw.rounded_rectangle((x - 146, 102, x + 146, 150), radius=12, fill=_INK)
            label(x, 126, title, 22, color, bold=True, anchor="mm")
            label(x - 280, 679, f"{reading:+.3f} rad", 27, color, bold=True)
        label(598, 679, "Drive off", 24, _MUTED, anchor="rm")
        label(1238, 679, f"Target {rows[i, 3]:+.2f} rad", 24, _MUTED, anchor="rm")
    elif lesson == 6:
        # Keep the scales fixed so a rebound can be read against the previous drop.
        for left, title, column, low, high, color in [
            (32, "BALL HEIGHT (m)", 1, 0.25, 0.55, "#ff9973"),
            (908, "CLOTH SAG (mm)", 2, 0, 90, _TEAL),
        ]:
            draw.rounded_rectangle((left, 108, left + 340, 280), radius=14, fill=_INK)
            label(left + 20, 136, title, 19, color, bold=True)
            for y, value in [(169, high), (254, low)]:
                label(left + 59, y, str(value), 16, _MUTED, anchor="rm")
                draw.line((left + 71, y, left + 318, y), fill="#385369", width=2)
            values = rows[: i + 1, column] * (1000 if column == 2 else 1)
            points = [
                (left + 71 + 247 * t / rows[-1, 0], 254 - 85 * (v - low) / (high - low))
                for t, v in zip(rows[: i + 1, 0], values)
            ]
            draw.line(points, fill=color, width=4)
            x, y = points[-1]
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=_PAPER)
        label(32, 679, f"Ball centre   {rows[i, 1]:.3f} m", 26, "#ff9973", bold=True)
        label(
            1246,
            679,
            f"Cloth sag   {1000 * rows[i, 2]:.1f} mm",
            26,
            _TEAL,
            bold=True,
            anchor="rm",
        )
    else:
        label(32, 679, f"Cloth span   {1000*rows[i,1]:.1f} mm", 25, _TEAL, bold=True)
        label(
            1246,
            679,
            f"Minimum gel height   {1000*rows[:i+1,2].min():.1f} mm",
            25,
            "#ff9973",
            bold=True,
            anchor="rm",
        )
        if reset:
            draw.rounded_rectangle((39, 121, 230, 176), radius=12, fill=_INK)
            label(134, 148, "RESET", 25, _TEAL, bold=True, anchor="mm")
    return np.asarray(canvas)


def _duration(lesson: int | str, i: int, last: int) -> int:
    """Number of video frames for one sampled state, with holds for inspection."""
    if i == 0:
        return 24
    if i == last:
        return 42
    if lesson in (3, 4, "cha") and i == last - 1:
        return 31
    if lesson == 1:
        return 4 if i < 22 else 1
    if lesson == 2:
        return 3
    if lesson == 3:
        return 10
    if lesson == 4:
        return 3 if i < 30 else 1
    if lesson == 5:
        return 2 if i < 36 else 1
    if lesson == 6:
        return 4 if 14 <= i <= 40 else 2
    return 2 if i < 24 else 1


def encode(folder: Path, lesson: int | str, source: Path, rows: np.ndarray) -> None:
    """Write a silent MP4 and a representative frame from native RGB captures."""
    stem, _, poster = _RECORDINGS[lesson]
    target = folder / stem
    folder.mkdir(exist_ok=True, parents=True)
    if not np.isfinite(rows).all():
        raise ValueError("Missing physics samples")
    with imageio.get_writer(
        target.with_suffix(".mp4"),
        fps=30,
        codec="libx264",
        pixelformat="yuv420p",
        output_params=["-crf", "17", "-threads", "3", "-movflags", "+faststart"],
        quality=None,
    ) as writer:
        for i in range(len(rows)):
            with Image.open(source / f"{i:03}.png") as exposure:
                frame = _annotate(lesson, np.asarray(exposure), rows, i)
            if i == poster:
                Image.fromarray(frame).save(target.with_suffix(".jpg"), quality=91)
            for _ in range(_duration(lesson, i, len(rows) - 1)):
                writer.append_data(frame)
