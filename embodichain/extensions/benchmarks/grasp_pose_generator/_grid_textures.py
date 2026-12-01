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

"""Page-local render textures for the low-resolution grasp cameras."""

from __future__ import annotations

from functools import cache
from hashlib import sha256
from pathlib import Path
from struct import unpack
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from embodichain.lab.sim import SimulationManager

__all__: list[str] = []


def _png_sampling_chunks(path: Path) -> dict[bytes, bytes]:
    """Read PNG color and sampler metadata, seeking past compressed pixels."""
    colors = {b"cHRM", b"gAMA", b"sRGB", b"iCCP", b"cICP", b"mDCV", b"cLLI"}
    chunks = {}
    with path.open("rb") as stream:
        stream.seek(8)  # PNG signature.
        while header := stream.read(8):
            size, kind = unpack(">I4s", header)
            if kind == b"IEND":
                break
            start = stream.tell()
            key = kind
            if kind in {b"tEXt", b"iTXt", b"zTXt"}:
                key = stream.read(min(size, 6)).partition(b"\0")[0]
            if kind in colors or key in {b"wrapS", b"wrapT"}:
                stream.seek(start)
                chunks[key] = header + stream.read(
                    size + 4
                )  # Include its original CRC.
            else:
                stream.seek(start + size + 4)
    return chunks


def configure_recording_textures(sim: SimulationManager, directory: Path) -> None:
    """Bound ordinary PNG/JPEG texture uploads to four times the 64-pixel view.

    Each page has its own temporary directory and simulation. All stations sharing
    a source texture reuse its reduced file through the end of scene teardown.
    USD package references have already been resolved by the scene at this point.
    """
    import cv2
    from PIL import Image

    texture_dir = directory / "recording_textures"
    texture_dir.mkdir(exist_ok=True)
    max_edge = 256

    @cache
    def map_file(value: str) -> str:
        path = Path(value)
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg"} or not path.is_file():
            return value
        with Image.open(path) as header:
            width, height = header.size
            if max(width, height) <= max_edge or header.mode == "CMYK":
                return value
            png = header.format == "PNG"

        pixels, kinds, metadata = cv2.imreadWithMetadata(
            value, flags=cv2.IMREAD_UNCHANGED
        )
        if pixels is None:
            raise ValueError(f"Could not read grid recording texture {path}")
        scale = max_edge / max(width, height)
        size = max(1, round(width * scale)), max(1, round(height * scale))
        reduced = cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)
        target = texture_dir / f"{sha256(value.encode()).hexdigest()}.png"
        if not cv2.imwriteWithMetadata(str(target), reduced, kinds, metadata):
            raise OSError(f"Could not write grid recording texture {target}")
        if png and (source_chunks := _png_sampling_chunks(path)):
            existing = _png_sampling_chunks(target)
            missing = b"".join(
                chunk for key, chunk in source_chunks.items() if key not in existing
            )
            if missing:
                # OpenCV handles the pixels and their bit depth. Insert original
                # sampling metadata immediately after the PNG signature and IHDR.
                data = target.read_bytes()
                target.write_bytes(data[:33] + missing + data[33:])
        return str(target)

    sim._spawn_scene._usd_texture_files.map_file = map_file
