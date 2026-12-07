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

"""Prepare photo-referenced PBR visuals for the local X-Humanoid URDFs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
from shutil import copy2
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image
import trimesh
from trimesh.visual.material import PBRMaterial

from embodichain.data import get_data_path
from embodichain.data.constants import EMBODICHAIN_DEFAULT_DATA_ROOT

__all__ = ["main"]

_VERSION = "reference-v1"
_OUTPUT_ROOT = Path(EMBODICHAIN_DEFAULT_DATA_ROOT) / "derived" / "x_humanoid"
_SURFACE_BREAK_DEGREES = 23


def _material(
    name: str,
    color: str,
    roughness: float,
    metallic: float = 0.0,
    *,
    emission: float = 0.0,
) -> PBRMaterial:
    rgb = np.frombuffer(bytes.fromhex(color), dtype=np.uint8) / 255.0
    linear = trimesh.visual.color.srgb_to_linear(rgb)
    return PBRMaterial(
        name=name,
        # Embedded sRGB swatches work with both the DexSim and glTF viewers'
        # color decoding. Every texel carries the same authored base color.
        baseColorTexture=Image.new("RGB", (4, 4), "#" + color),
        baseColorFactor=[1.0, 1.0, 1.0, 1.0],
        roughnessFactor=roughness,
        metallicFactor=metallic,
        emissiveFactor=linear * emission,
    )


_MATERIALS = {
    "tianyi_shell": _material("Tianyi pearl gray enclosure", "d6dce6", 0.36, 0.12),
    "tiangong_shell": _material("Tiangong cool white enclosure", "ebedf0", 0.34, 0.08),
    "chassis_silver": _material("Tianyi satin silver chassis", "939da9", 0.42, 0.25),
    "graphite": _material("Satin graphite housing", "30353e", 0.40, 0.16),
    "dark_joint": _material("Dark joint cap", "1e232a", 0.43, 0.10),
    "black_shell": _material("Gloss black shell", "171d26", 0.26),
    "sensor_glass": _material("Smoked blue optical window", "152634", 0.15, 0.20),
    "metal": _material("Satin metal trim", "a2adb9", 0.32, 0.58),
    "rubber": _material("Charcoal rubber", "1b1e23", 0.72),
    "teal": _material("Cyan-green indicator", "21c8bd", 0.25, emission=0.28),
}
_MATERIAL_IDS = {name: index for index, name in enumerate(_MATERIALS)}


@dataclass(frozen=True)
class _Paint:
    base: str
    # Ranks are zero-based by descending area within the pinned STL.
    components: dict[str, tuple[int, ...]] = field(default_factory=dict)
    surfaces: dict[str, tuple[int, ...]] = field(default_factory=dict)


_TIANYI = {
    "base": _Paint(
        "graphite",
        {"tianyi_shell": (1, 2, 4, 5)},
        {"chassis_silver": (12, 13), "rubber": (22, 23)},
    ),
    "first_leg_pitch_link": _Paint("graphite", {"metal": (4, 5)}),
    "second_leg_pitch_link": _Paint("graphite"),
    "waist_pitch_link": _Paint("graphite", {"metal": (4,)}),
    "body_yaw_link": _Paint(
        "graphite",
        {"tianyi_shell": (0, 1, 2), "teal": (113,)},
        {"dark_joint": (7, 15, 16, 17, 20)},
    ),
    "head_yaw_link": _Paint("black_shell"),
    "head_pitch_link": _Paint("black_shell"),
    "head_roll_link": _Paint("black_shell", {"metal": (7,)}),
    "camera_head_link": _Paint("metal", {"sensor_glass": (2, 7, 8, 10)}),
    "shoulder_pitch_link": _Paint("dark_joint"),
    "shoulder_roll_link": _Paint("tianyi_shell", {"dark_joint": (2,)}),
    "shoulder_yaw_link": _Paint("graphite", {"tianyi_shell": (0,)}),
    "elbow_pitch_link": _Paint("tianyi_shell", {"dark_joint": (2,)}),
    "elbow_yaw_link": _Paint("graphite", {"tianyi_shell": (0, 1, 2)}),
    "wrist_pitch_link": _Paint("dark_joint", {"tianyi_shell": (1, 2)}),
    "wrist_roll_link": _Paint("dark_joint", {"metal": (1,)}),
}

_TIANGONG = {
    "pelvis": _Paint("graphite", {"tiangong_shell": (1, 8)}),
    "hip_pitch_link": _Paint("dark_joint", {"tiangong_shell": (1, 6)}),
    "hip_roll_link": _Paint("graphite", {"tiangong_shell": (1, 2)}),
    "hip_yaw_l_link": _Paint("graphite", {"tiangong_shell": (0, 1)}),
    # The right thigh's outer panel is fragmented in the source tessellation.
    "hip_yaw_r_link": _Paint("tiangong_shell", {"graphite": (1, 2, 5, 7, 8, 11)}),
    "knee_pitch_link": _Paint(
        "graphite", {"tiangong_shell": (0, 1, 2), "dark_joint": (4,)}
    ),
    "ankle_pitch_link": _Paint("graphite"),
    "ankle_roll_link": _Paint("dark_joint", {"rubber": (1, 2)}),
    "imu_waist_link": _Paint("graphite"),
    "waist_yaw_link": _Paint("graphite"),
    "waist_roll_link": _Paint("graphite"),
    "waist_pitch_link": _Paint("graphite", {"tiangong_shell": (0, 1)}),
    "camera_body_front_link": _Paint("black_shell", {"sensor_glass": (1,)}),
    "imu_head_link": _Paint("black_shell"),
    "radar_head_link": _Paint("black_shell", {"sensor_glass": (1,)}),
    "head_yaw_link": _Paint("black_shell", surfaces={"sensor_glass": (4, 12)}),
    "head_pitch_link": _Paint("black_shell"),
    "camera_head_link": _Paint("black_shell", {"sensor_glass": (1, 2, 3)}),
    "shoulder_pitch_link": _Paint("dark_joint"),
    "shoulder_roll_link": _Paint(
        "tiangong_shell", {"dark_joint": (2,)}, {"dark_joint": (8,)}
    ),
    "shoulder_yaw_link": _Paint("graphite", {"tiangong_shell": (0,)}),
    "elbow_pitch_link": _Paint("graphite", {"tiangong_shell": (0, 1)}),
    "elbow_yaw_link": _Paint("tiangong_shell", {"dark_joint": (2,)}),
    "wrist_pitch_link": _Paint("dark_joint", {"tiangong_shell": (0,)}),
    "wrist_roll_link": _Paint("dark_joint"),
    "left_tcp_link": _Paint("dark_joint"),
    "right_tcp_link": _Paint("dark_joint"),
}


@dataclass(frozen=True)
class _Model:
    asset: str
    source_digest: str
    references: tuple[str, ...]
    paint: dict[str, _Paint]


_MODELS = {
    "XHumanoidTianyi2Pro": _Model(
        "XHumanoidTianyi2Pro/tianyi_urdf.urdf",
        "74de216a3d4ad50b807c41139359dfde792ca6488f3e6a6158f5a279779fd7f0",
        ("https://www.x-humanoid.com/detail/tianyi.html",),
        _TIANYI,
    ),
    "XHumanoidTiangong3": _Model(
        "XHumanoidTiangong3/tiangong3.urdf",
        "4a931a310b1168fafb2cc4668483863123c5ed96f4a125f49ac1572009140a8c",
        (
            "https://www.x-humanoid.com/detail/jstg.html",
            "https://www.x-humanoid.com/m/news-view-269.html",
        ),
        _TIANGONG,
    ),
}


def _assign_groups(
    material_ids: np.ndarray,
    mesh: trimesh.Trimesh,
    adjacency: np.ndarray,
    overrides: dict[str, tuple[int, ...]],
) -> None:
    labels = trimesh.graph.connected_component_labels(
        adjacency, node_count=len(mesh.faces)
    )
    areas = np.bincount(labels, weights=mesh.area_faces)
    order = np.argsort(-areas, kind="stable")
    by_label = np.full(len(areas), -1, dtype=np.int8)
    for name, ranks in overrides.items():
        by_label[order[list(ranks)]] = _MATERIAL_IDS[name]
    changes = by_label[labels]
    selected = changes >= 0
    material_ids[selected] = changes[selected]


def _write_glb(source: Path, paint: _Paint, target: Path) -> dict[str, int]:
    mesh = trimesh.load_mesh(source)
    ids = np.full(len(mesh.faces), _MATERIAL_IDS[paint.base], dtype=np.int8)
    if paint.components:
        _assign_groups(ids, mesh, mesh.face_adjacency, paint.components)
    if paint.surfaces:
        smooth = mesh.face_adjacency_angles < np.deg2rad(_SURFACE_BREAK_DEGREES)
        _assign_groups(ids, mesh, mesh.face_adjacency[smooth], paint.surfaces)

    scene = trimesh.Scene()
    counts = {}
    for name, material in _MATERIALS.items():
        mask = ids == _MATERIAL_IDS[name]
        if np.any(mask):
            part = mesh.submesh([mask], repair=False, append=True)
            part.visual = trimesh.visual.TextureVisuals(
                uv=np.full((len(part.vertices), 2), 0.5, dtype=np.float32),
                material=material,
            )
            scene.add_geometry(part, geom_name=name, node_name=name)
            counts[name] = len(part.faces)
    if sum(counts.values()) != len(mesh.faces):
        raise ValueError(f"Material assignment changed the face count of {source}.")
    target.write_bytes(trimesh.exchange.gltf.export_glb(scene, include_normals=True))
    return counts


def _verify_source(model: _Model, source: Path, tree: ET.Element) -> None:
    digest = sha256(source.read_bytes())
    dependencies = sorted({mesh.attrib["filename"] for mesh in tree.iter("mesh")})
    for name in dependencies:
        mesh = (source.parent / name).resolve()
        if not mesh.is_relative_to(source.parent) or mesh.suffix.lower() != ".stl":
            raise ValueError(f"Expected a local STL in the source model: {name}")
        digest.update(name.encode() + b"\0")
        with mesh.open("rb") as stream:
            digest.update(file_digest(stream, "sha256").digest())
    if digest.hexdigest() != model.source_digest:
        raise ValueError(
            f"{source} does not match the geometry used to author the materials."
        )


def _prepare_model(robot: str, model: _Model, output_root: Path) -> Path:
    source = Path(get_data_path(model.asset)).resolve()
    tree = ET.parse(source)
    _verify_source(model, source, tree.getroot())
    destination = output_root / robot / _VERSION
    output_urdf = destination / source.name
    if destination.exists():
        raise FileExistsError(
            f"{destination} already exists. Select another --output-root to rebuild it."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".prepare-", dir=destination.parent) as temp:
        stage = Path(temp) / "model"
        (stage / "visuals").mkdir(parents=True)
        colliders = sorted(
            {
                mesh.attrib["filename"]
                for mesh in tree.findall(".//collision/geometry/mesh")
            }
        )
        for name in colliders:
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            copy2(source.parent / name, target)

        triangles = {}
        for link in tree.findall("link"):
            name = link.attrib["name"]
            visual = link.find("visual")
            mesh = visual.find("geometry/mesh")
            shared = re.sub(r"_[lr]_link$", "_link", name)
            paint = model.paint[name if name in model.paint else shared]
            path = f"visuals/{name}.glb"
            counts = _write_glb(
                source.parent / mesh.attrib["filename"], paint, stage / path
            )
            triangles[name] = counts
            mesh.set("filename", path)
            visual.remove(visual.find("material"))

        tree.write(stage / source.name, encoding="utf-8", xml_declaration=True)
        manifest = {
            "robot": robot,
            "version": _VERSION,
            "source_asset": model.asset,
            "source_bundle_sha256": model.source_digest,
            "references": model.references,
            "appearance": "Photo-referenced approximation. PBR factors are artist estimates.",
            "triangles_by_link_and_material": triangles,
        }
        (stage / "appearance.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(destination)
    return output_urdf


def main() -> None:
    """Build and print the local, portable colored URDF bundles."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robot", choices=_MODELS, help="Build only the selected model."
    )
    parser.add_argument("--output-root", type=Path, default=_OUTPUT_ROOT)
    args = parser.parse_args()
    for name in (args.robot,) if args.robot else _MODELS:
        print(
            _prepare_model(name, _MODELS[name], args.output_root.expanduser().resolve())
        )


if __name__ == "__main__":
    main()
