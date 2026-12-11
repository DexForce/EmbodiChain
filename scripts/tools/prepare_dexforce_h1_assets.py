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

"""Prepare the supplied H1 URDF and GLBs for the DexSim asset archive."""

from __future__ import annotations

import argparse
from decimal import Decimal
from io import BytesIO
import json
from pathlib import Path
from struct import pack, unpack_from
from tempfile import NamedTemporaryFile
from typing import Any
import xml.etree.ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from PIL import Image

__all__ = ["main"]

# W1 V030's documented V021 plastic palette.
_W1_PLASTIC_COLORS = {"塑胶 (2)": (248, 195, 73), "塑胶": (46, 46, 46)}
_W1_ROUGHNESS = 0.408248290463863
_JSON_CHUNK = 0x4E4F534A
_BIN_CHUNK = 0x004E4942


def _append_buffer_view(
    model: dict[str, Any], binary: bytearray, content: bytes
) -> int:
    binary.extend(b"\x00" * (-len(binary) % 4))
    views = model["bufferViews"]
    views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(content)})
    binary.extend(content)
    return len(views) - 1


def _add_base_color_texture(
    model: dict[str, Any], binary: bytearray, color: tuple[int, int, int]
) -> int:
    image = BytesIO()
    Image.new("RGB", (4, 4), color).save(image, "PNG")
    view = _append_buffer_view(model, binary, image.getvalue())
    images = model.setdefault("images", [])
    images.append({"bufferView": view, "mimeType": "image/png"})
    textures = model.setdefault("textures", [])
    textures.append({"source": len(images) - 1})
    return len(textures) - 1


def _add_palette_uvs(
    model: dict[str, Any], binary: bytearray, plastic_ids: set[int]
) -> None:
    attributes = [
        primitive["attributes"]
        for mesh in model["meshes"]
        for primitive in mesh["primitives"]
        if primitive.get("material") in plastic_ids
        and "TEXCOORD_0" not in primitive["attributes"]
    ]
    if not attributes:
        return

    accessors = model["accessors"]
    counts = {accessors[entry["POSITION"]]["count"] for entry in attributes}
    # The source meshes have no UVs. A constant coordinate samples the solid
    # palette without altering positions, indices or normals.
    view = _append_buffer_view(model, binary, pack("<ff", 0.5, 0.5) * max(counts))
    model["bufferViews"][view].update(byteStride=8, target=34962)
    uv_by_count = {}
    for count in sorted(counts):
        uv_by_count[count] = len(accessors)
        accessors.append(
            {"bufferView": view, "componentType": 5126, "count": count, "type": "VEC2"}
        )
    for entry in attributes:
        entry["TEXCOORD_0"] = uv_by_count[accessors[entry["POSITION"]]["count"]]


def _align_plastics(source: bytes) -> bytes:
    magic, version, total, json_size, json_kind = unpack_from("<4sIIII", source)
    bin_header = 20 + json_size
    bin_size, bin_kind = unpack_from("<II", source, bin_header)
    bin_start = bin_header + 8
    if (magic, version, json_kind, bin_kind) != (
        b"glTF",
        2,
        _JSON_CHUNK,
        _BIN_CHUNK,
    ) or (total != len(source) or bin_start + bin_size != total):
        raise ValueError("Expected a GLB 2.0 mesh with one embedded buffer.")

    model = json.loads(source[20:bin_header])
    (buffer,) = model["buffers"]
    if "uri" in buffer or buffer["byteLength"] > bin_size:
        raise ValueError("Expected the geometry in the GLB binary chunk.")
    binary = bytearray(source[bin_start : bin_start + buffer["byteLength"]])

    plastic_ids = set()
    for index, material in enumerate(model.get("materials", [])):
        color = _W1_PLASTIC_COLORS.get(material.get("name"))
        if color is None:
            continue
        plastic_ids.add(index)
        texture = _add_base_color_texture(model, binary, color)
        # Using a texture follows W1's sRGB path. DexSim's Assimp path
        # interprets constant GLB base-color factors as sRGB values.
        material["pbrMetallicRoughness"].update(
            baseColorFactor=[1.0, 1.0, 1.0, 1.0],
            baseColorTexture={"index": texture},
            metallicFactor=0.0,
            roughnessFactor=_W1_ROUGHNESS,
        )
        material.get("extensions", {}).pop("KHR_materials_specular", None)

    if not plastic_ids:
        return source

    _add_palette_uvs(model, binary, plastic_ids)
    buffer["byteLength"] = len(binary)
    binary.extend(b"\x00" * (-len(binary) % 4))
    encoded = json.dumps(model, ensure_ascii=False, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 4)
    header = pack(
        "<4sIIII",
        b"glTF",
        2,
        28 + len(encoded) + len(binary),
        len(encoded),
        _JSON_CHUNK,
    )
    return b"".join((header, encoded, pack("<II", len(binary), _BIN_CHUNK), binary))


def _write_file(archive: ZipFile, name: str, content: bytes) -> None:
    entry = ZipInfo(name)
    entry.external_attr = 0o100644 << 16
    archive.writestr(entry, content, ZIP_DEFLATED, compresslevel=9)


def _build_archive(source_dir: Path, output: Path) -> None:
    source_dir = source_dir.resolve()
    robot = ET.parse(source_dir / "h1_glb.urdf").getroot()
    for capsule in robot.findall(".//collision/geometry/capsule"):
        # DexSim's URDF importer takes the full end-to-end capsule length.
        radius = Decimal(capsule.attrib["radius"])
        cylinder_length = Decimal(capsule.attrib["length"])
        capsule.set("length", format(cylinder_length + 2 * radius, "f"))

    meshes = sorted({Path(mesh.attrib["filename"]) for mesh in robot.iter("mesh")})
    for mesh in meshes:
        path = (source_dir / mesh).resolve()
        if mesh.parent != Path("glb") or not path.is_relative_to(source_dir):
            raise ValueError(f"Expected an H1 mesh under glb/, got {mesh!s}")
        if not path.is_file():
            raise FileNotFoundError(path)

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with ZipFile(stream, "w") as archive:
                # Open3D expects a directory entry before its children.
                directory = ZipInfo("glb/")
                directory.external_attr = (0o40755 << 16) | 0x10
                archive.writestr(directory, b"")
                _write_file(
                    archive,
                    "h1.urdf",
                    ET.tostring(robot, encoding="utf-8", xml_declaration=True),
                )
                for mesh in meshes:
                    _write_file(
                        archive,
                        mesh.as_posix(),
                        _align_plastics((source_dir / mesh).read_bytes()),
                    )
            stream.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


def main() -> None:
    """Package the model under a caller-selected ZIP path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir", type=Path, required=True, help="H1 URDF directory."
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Destination ZIP path."
    )
    args = parser.parse_args()
    _build_archive(args.source_dir, args.output)


if __name__ == "__main__":
    main()
