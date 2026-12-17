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

"""Derive the H1 white shell from the registered H1 visual meshes."""

from __future__ import annotations

from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
from struct import pack, unpack_from
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

from PIL import Image

from embodichain.data.constants import EMBODICHAIN_DEFAULT_DATA_ROOT

__all__: list[str] = []

_H1_APPEARANCES = ("yellow", "white")
_YELLOW = (248, 195, 73)
_WHITE = (232, 231, 225)
_SHELL_MATERIAL = "塑胶 (2)"
_SHELL_MESH_COUNT = 25
_CACHE_VERSION = "white-v1"


def _white_shell(source: bytes) -> bytes:
    """Retarget only the H1 shell material's embedded sRGB color."""
    magic, version, total, json_size, json_type = unpack_from("<4sIII4s", source)
    bin_header = 20 + json_size
    if (magic, version, total, json_type) != (b"glTF", 2, len(source), b"JSON"):
        raise ValueError("H1 appearance requires a GLB 2.0 mesh.")
    model = json.loads(source[20:bin_header])
    pbr = [
        material["pbrMetallicRoughness"]
        for material in model.get("materials", [])
        if material.get("name") == _SHELL_MATERIAL
    ]
    if not pbr:
        return source
    bin_size, bin_type = unpack_from("<I4s", source, bin_header)
    bin_start = bin_header + 8
    (buffer,) = model["buffers"]
    if (
        bin_type != b"BIN\x00"
        or bin_start + bin_size != total
        or "uri" in buffer
        or buffer["byteLength"] > bin_size
    ):
        raise ValueError("H1 appearance requires one embedded GLB buffer.")
    binary = bytearray(source[bin_start : bin_start + buffer["byteLength"]])

    for material in pbr:
        texture = model["textures"][material["baseColorTexture"]["index"]]
        image = model["images"][texture["source"]]
        view = model["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        with Image.open(BytesIO(binary[start : start + view["byteLength"]])) as swatch:
            if swatch.convert("RGB").getextrema() != tuple(
                (channel, channel) for channel in _YELLOW
            ):
                raise ValueError("Expected the W1-aligned H1 yellow shell texture.")
            white = BytesIO()
            Image.new("RGB", swatch.size, _WHITE).save(white, "PNG")

        # Append a new texture so any other usage of the source swatch stays intact.
        content = white.getvalue()
        binary.extend(b"\x00" * (-len(binary) % 4))
        views, images, textures = (
            model["bufferViews"],
            model["images"],
            model["textures"],
        )
        views.append(
            {"buffer": 0, "byteOffset": len(binary), "byteLength": len(content)}
        )
        binary.extend(content)
        images.append({"bufferView": len(views) - 1, "mimeType": "image/png"})
        textures.append({**texture, "source": len(images) - 1})
        material["baseColorTexture"]["index"] = len(textures) - 1

    buffer["byteLength"] = len(binary)
    binary.extend(b"\x00" * (-len(binary) % 4))
    encoded = json.dumps(model, ensure_ascii=False, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 4)
    return b"".join(
        (
            pack(
                "<4sIII4s",
                b"glTF",
                2,
                28 + len(encoded) + len(binary),
                len(encoded),
                b"JSON",
            ),
            encoded,
            pack("<I4s", len(binary), b"BIN\x00"),
            binary,
        )
    )


def _white_urdf(source: Path) -> Path:
    """Materialize a content-addressed white H1 that retains the original URDF."""
    source = source.resolve()
    urdf = source.read_bytes()
    model = ET.fromstring(urdf)
    meshes = sorted({Path(mesh.attrib["filename"]) for mesh in model.iter("mesh")})
    digest = sha256(urdf)
    mesh_digests = {}
    for mesh in meshes:
        path = (source.parent / mesh).resolve()
        if (
            mesh.parent != Path("glb")
            or mesh.suffix != ".glb"
            or not path.is_relative_to(source.parent)
        ):
            raise ValueError(f"Expected an H1 mesh under glb/, got {mesh!s}.")
        with path.open("rb") as stream:
            mesh_digests[mesh] = file_digest(stream, "sha256").digest()
        digest.update(mesh.as_posix().encode() + b"\x00")
        digest.update(mesh_digests[mesh])

    cache = (
        Path(EMBODICHAIN_DEFAULT_DATA_ROOT) / "derived" / "DexforceH1" / _CACHE_VERSION
    )
    target = cache / digest.hexdigest()
    entrypoint = target / "h1.urdf"
    if entrypoint.is_file():
        return entrypoint

    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".h1-", dir=cache) as scratch:
        staged = Path(scratch) / "model"
        (staged / "glb").mkdir(parents=True)
        (staged / entrypoint.name).write_bytes(urdf)
        changed = 0
        for mesh, expected in mesh_digests.items():
            original = (source.parent / mesh).read_bytes()
            if sha256(original).digest() != expected:
                raise ValueError(
                    f"H1 mesh {mesh!s} changed while preparing the white appearance."
                )
            variant = _white_shell(original)
            changed += variant is not original
            (staged / mesh).write_bytes(variant)
        if changed != _SHELL_MESH_COUNT:
            raise ValueError(
                f"Expected {_SHELL_MESH_COUNT} H1 shell meshes, found {changed}."
            )
        try:
            staged.rename(target)
        except OSError:
            # Another process can publish the same complete immutable bundle.
            if not entrypoint.is_file():
                raise
    return entrypoint
