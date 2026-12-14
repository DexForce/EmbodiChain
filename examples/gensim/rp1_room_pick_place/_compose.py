# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------
"""Compose synchronized task clips into a four-panel preview."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

from ._scene_inputs import CASES

FPS = 24


def probe(path: Path) -> dict:
    """Return the video stream dimensions, frame rate and frame count."""
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,codec_name,nb_frames,r_frame_rate",
            "-of",
            "json",
            str(path),
        ],
        text=True,
    )
    return json.loads(raw)["streams"][0]


def encode(inputs: list[Path], graph: str, output: Path, count: int) -> None:
    """Write a checked, fast-start H.264 video."""
    draft = output.with_name("." + output.name)
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    for clip in inputs:
        cmd.extend(["-i", str(clip)])
    cmd.extend(
        [
            "-filter_complex_threads",
            "3",
            "-filter_complex",
            graph,
            "-map",
            "[out]",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "17",
            "-threads",
            "8",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(FPS),
            "-movflags",
            "+faststart",
            str(draft),
        ]
    )
    subprocess.run(cmd, check=True)
    video = probe(draft)
    if (
        video["width"],
        video["height"],
        video["r_frame_rate"],
        int(video["nb_frames"]),
    ) != (1920, 1080, f"{FPS}/1", count):
        raise ValueError(f"Unexpected output stream in {draft}: {video}")
    draft.replace(output)


def compose(output: Path) -> None:
    """Stack four 960×540, 24 fps clips and hold the final frame of each."""
    clips = [output / "clips" / f"{case}.mp4" for case in CASES]
    counts = []
    for clip in clips:
        info = probe(clip)
        if (info["width"], info["height"], info["r_frame_rate"]) != (960, 540, "24/1"):
            raise ValueError(f"Unexpected clip geometry or cadence: {clip}")
        counts.append(int(info["nb_frames"]))
    total = max(counts) + FPS // 2
    filters = [
        f"[{i}:v]setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop={total-count}[{tag}]"
        for i, (count, tag) in enumerate(zip(counts, "abcd", strict=True))
    ]
    filters.append(
        "[a][b][c][d]xstack=inputs=4:layout=0_0|960_0|0_540|960_540,"
        "drawbox=x=959:y=0:w=2:h=1080:color=0x15202a:t=fill,"
        "drawbox=x=0:y=539:w=1920:h=2:color=0x15202a:t=fill,setsar=1[out]"
    )
    encode(clips, ";".join(filters), output / "rp1_room_pick_place.mp4", total)
