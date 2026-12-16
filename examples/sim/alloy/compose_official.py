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

"""Encode side-by-side native Alloy camera renders and a clean host-only reel."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from collections.abc import Iterator
from typing import BinaryIO
from functools import lru_cache
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont
import numpy as np

TITLES = {
    "01_drop_box": "Box drop",
    "02_gripper_lift": "Gripper lift and hold",
    "cloth_on_ball": "Cloth draped over a sphere",
    "cloth_and_rigid": "Ball dropped onto a cloth-covered table",
    "soft_fluid_cup": "Water at rest in a cup",
    "tilt_pour": "Tilt pour",
}


@contextmanager
def encoder(path: Path, size: tuple[int, int], fps: int) -> Iterator[BinaryIO]:
    w, h = size
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        yield proc.stdin
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"Encoding failed for {path}")


@lru_cache(maxsize=16)
def read_rgb(path: Path) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")


def compose(
    frames: Path, out: Path, dexsim: Path | None = None, *, case: str | None = None
) -> None:
    """Use native host captures or Alloy-camera replays in the left-hand column."""
    out.mkdir(exist_ok=True, parents=True)
    fontroot = Path("/usr/share/fonts/truetype/dejavu")
    small = ImageFont.truetype(str(fontroot / "DejaVuSans.ttf"), 18)
    heading = ImageFont.truetype(str(fontroot / "DejaVuSans-Bold.ttf"), 34)
    label = ImageFont.truetype(str(fontroot / "DejaVuSans.ttf"), 24)
    titles = {case: TITLES[case]} if case else TITLES
    first = next(iter(titles))
    first_frame = json.loads((frames / first / "frames.json").read_text())["upstream"][
        0
    ]["file"]
    w, h = read_rgb(frames / first / first_frame).size
    size = (2 * w + 80, h + 190)
    manifest = []
    comparison_name = (
        "dexsim-vs-alloy.mp4" if dexsim else "alloy-native-camera-comparison.mp4"
    )
    solo_name = "embodichain-dexsim.mp4" if dexsim else "embodichain-native-camera.mp4"
    with (
        encoder(out / comparison_name, size, 24) as video,
        encoder(out / solo_name, (w, h), 24) as solo,
    ):
        for case, title in titles.items():
            d = frames / case
            spec = json.loads((d / "frames.json").read_text())
            right = spec["upstream"]
            left_dir = d
            if dexsim:
                left_dir = dexsim / case / "dexsim-camera"
                with np.load(dexsim / case / "traj.npz") as record:
                    clock = record["t"] - record["t"][0]
                left = []
                for frame in right:
                    i = int(abs(clock - frame["time"]).argmin())
                    if abs(clock[i] - frame["time"]) > 1e-5:
                        raise ValueError(
                            f"{case}: no DexSim frame for t={frame['time']}"
                        )
                    left.append({"time": float(clock[i]), "file": f"{i:04d}.png"})
                manifest.append(
                    {
                        "case": case,
                        "eye": spec["eye"],
                        "target": spec["target"],
                        "fov": spec["fov"],
                        "host_renderer": "DexSim OfflineRT",
                        "host_spp": 32,
                        "host": left,
                        "alloy_reference": spec,
                    }
                )
            else:
                if "host" not in spec:
                    raise ValueError(f"{case}: reference-only frames require --dexsim")
                left = spec["host"]
                if len(left) != len(right) or any(
                    abs(a["time"] - b["time"]) >= 1e-5 for a, b in zip(left, right)
                ):
                    raise ValueError(f"{case}: host and upstream frame times differ")
                manifest.append(spec)
            base = Image.new("RGB", size, (243, 245, 242))
            draw = ImageDraw.Draw(base)
            draw.text(
                (24, 12),
                "DEXSIM  /  ALLOY" if dexsim else "ALLOY  /  NATIVE CAMERA",
                font=small,
                fill=(38, 96, 102),
            )
            draw.text((24, 43), title, font=heading, fill=(25, 42, 52))
            x2 = w + 56
            for x, txt in (
                (
                    24,
                    (
                        "EmbodiChain · DexSim OfflineRT"
                        if dexsim
                        else "EmbodiChain · host trajectory"
                    ),
                ),
                (
                    x2,
                    (
                        "Alloy · native camera"
                        if dexsim
                        else "Alloy · upstream trajectory"
                    ),
                ),
            ):
                draw.text((x, 104), txt, font=label, fill=(25, 42, 52))
            draw.text(
                (24, h + 150),
                (
                    "DexSim camera RGB  ·  32 spp"
                    if dexsim
                    else f"Alloy camera  ·  Full path tracing  ·  {spec['spp']} spp"
                ),
                font=small,
                fill=(73, 93, 97),
            )
            draw.text(
                (x2, h + 150),
                (
                    f"Alloy camera RGB  ·  {spec['spp']} spp"
                    if dexsim
                    else "Shared scene assets, view and lighting"
                ),
                font=small,
                fill=(73, 93, 97),
            )
            for j in range(96):
                idx = min(len(left) - 1, round((len(left) - 1) * min(1, j / 81)))
                a = read_rgb(left_dir / left[idx]["file"])
                b = read_rgb(d / right[idx]["file"])
                assert a.size == b.size == (w, h)
                im = base.copy()
                im.paste(a, (24, 141))
                im.paste(b, (x2, 141))
                dr = ImageDraw.Draw(im)
                dr.text(
                    (size[0] - 195, 58),
                    f't = {left[idx]["time"]:.2f} s',
                    font=small,
                    fill=(73, 93, 97),
                )
                video.write(im.tobytes())
                solo.write(a.tobytes())
    (out / "camera-settings.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("frames", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--dexsim",
        type=Path,
        help="Use live DexSim OfflineRT captures from this results directory",
    )
    p.add_argument(
        "--case", choices=TITLES, help="Encode one example instead of the full reel"
    )
    args = p.parse_args()
    compose(args.frames, args.out, args.dexsim, case=args.case)
