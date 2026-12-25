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

"""Render geometry, H1 material references, and lighting for the MicroDuck lab."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from embodichain.lab.sim import SimulationManager
from embodichain.lab.sim.cfg import LightCfg, VisualObjectCfg
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.sim.scene import SceneFragment
from embodichain.lab.sim.shapes import MeshCfg

LAYOUT_PATH = Path(__file__).with_name("layout.json")
FONTS = Path("/usr/share/fonts/opentype/urw-base35")


def _rgb(value: str) -> list[float]:
    return [int(value[i : i + 2], 16) / 255 for i in (0, 2, 4)]


def _paint(
    name: str,
    color: str,
    roughness: float,
    metallic: float = 0.0,
    emission: float = 0.0,
) -> VisualMaterialCfg:
    rgb = _rgb(color)
    return VisualMaterialCfg(
        uid=f"lab_{name}",
        base_color=[*rgb, 1.0],
        roughness=roughness,
        metallic=metallic,
        emissive=rgb if emission else [0, 0, 0],
        emissive_intensity=emission,
    )


def texture_material(root: Path, finish: str) -> VisualMaterialCfg:
    """Use the albedo, roughness and normal maps graded for H1 Motion Lab."""
    maps = {
        key: root / f"{finish}-{key}.{ext}"
        for key, ext in (("color", "jpg"), ("rough", "jpg"), ("normal", "png"))
    }
    missing = [path for path in maps.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing the H1 Motion Lab material map {missing[0]}")
    return VisualMaterialCfg(
        uid=f"lab_{finish}",
        base_color=[1, 1, 1, 1],
        roughness=1.0,
        base_color_texture=str(maps["color"]),
        normal_texture=str(maps["normal"]),
        roughness_texture=str(maps["rough"]),
    )


class Surface:
    """Accumulate hard-edge architectural surfaces in source metre coordinates."""

    def __init__(self, repeat: tuple[float, float] = (1.0, 1.0)) -> None:
        self.repeat = repeat
        self.points: list[np.ndarray] = []
        self.faces: list[tuple[int, int, int]] = []
        self.normals: list[np.ndarray] = []
        self.uv: list[np.ndarray] = []

    def face(self, vertices, uv=None) -> None:
        p = np.asarray(vertices, dtype=np.float32)
        normal = np.cross(p[1] - p[0], p[-1] - p[0])
        normal /= np.linalg.norm(normal)
        offset = len(self.points)
        axes = ((1, 2), (0, 2), (0, 1))[int(np.abs(normal).argmax())]
        self.uv.extend(p[:, axes] / self.repeat if uv is None else uv)
        self.points.extend(p)
        self.normals.extend([normal] * len(p))
        self.faces.extend(
            (offset, offset + n, offset + n + 1) for n in range(1, len(p) - 1)
        )

    def floor(self, x1: float, y1: float, x2: float, y2: float, z: float) -> None:
        self.face(((x1, y1, z), (x2, y1, z), (x2, y2, z), (x1, y2, z)))

    def line(
        self, a: tuple[float, float], b: tuple[float, float], width: float, z: float
    ) -> None:
        p, q = np.asarray(a), np.asarray(b)
        direction = q - p
        side = (
            np.array([-direction[1], direction[0]])
            * width
            / (2 * np.linalg.norm(direction))
        )
        xy = np.array((p - side, q - side, q + side, p + side))
        self.face(np.column_stack((xy, np.full(4, z))))

    def box(self, center, size, bevel: float = 0.0) -> None:
        x, y, z = np.asarray(size) / 2
        b = min(bevel, x * 0.85, y * 0.85, z * 0.85)
        corners = (
            [
                (-x + b, -y),
                (x - b, -y),
                (x, -y + b),
                (x, y - b),
                (x - b, y),
                (-x + b, y),
                (-x, y - b),
                (-x, -y + b),
            ]
            if b
            else [(-x, -y), (x, -y), (x, y), (-x, y)]
        )
        low = np.array([[a, b, -z] for a, b in corners]) + center
        high = np.array([[a, b, z] for a, b in corners]) + center
        self.face(low[::-1])
        self.face(high)
        for i in range(len(corners)):
            j = (i + 1) % len(corners)
            self.face((low[i], low[j], high[j], high[i]))

    def arc(
        self, center, radius: float, start: float, stop: float, width: float, z: float
    ) -> None:
        angles = np.linspace(start, stop, max(12, int(40 * (stop - start))))
        points = np.column_stack((np.cos(angles), np.sin(angles))) * radius + center
        for first, second in zip(points, points[1:]):
            self.line(first, second, width, z)

    def config(self, name: str, material: VisualMaterialCfg) -> VisualObjectCfg:
        """Describe a nonempty render mesh without touching a World."""
        return VisualObjectCfg(
            uid=f"venue_{name}",
            shape=MeshCfg(
                vertices=np.asarray(self.points, dtype=np.float32),
                triangles=np.asarray(self.faces, dtype=np.int32),
                normals=np.asarray(self.normals, dtype=np.float32),
                uv_coords=np.asarray(self.uv, dtype=np.float32),
                visual_material=material,
            ),
        )


def _lettering_font(
    filename: str, size: int
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (str(FONTS / filename), "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _lettering(path: Path, title: str, accent: str) -> None:
    """Author the wayfinding plaque texture for this bay."""
    image = Image.new("RGB", (1536, 402), "#253139")
    draw = ImageDraw.Draw(image)
    white, sub = "#f1eedf", "#b2c1bd"
    face = _lettering_font("NimbusSansNarrow-Bold.otf", 127)
    small = _lettering_font("NimbusSans-Bold.otf", 46)
    draw.rectangle((0, 0, 12, 401), fill="#" + accent)
    draw.text((73, 47), "MICRODUCK  /  MOTION LAB", font=small, fill=sub)
    draw.text((74, 125), title, font=face, fill=white)
    draw.rectangle((76, 333, 302, 337), fill="#" + accent)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def _light(
    scene: SimulationManager, name: str, position, target, size, color, power
) -> None:
    direction = tuple(np.asarray(target) - position)
    scene.add_light(
        LightCfg(
            uid=f"lab_{name}",
            light_type="rect",
            init_pos=position,
            direction=direction,
            rect_width=size[0],
            rect_height=size[1],
            color=color,
            intensity=power,
        )
    )


def _paint_floor(zone: str, surface: dict[str, Surface], data: dict) -> None:
    x1, y1, x2, y2 = data["pad"]
    surface[data["finish"]].floor(x1, y1, x2, y2, 0.0001)
    marks = surface["line"]
    accents = surface["accent"]
    for y in (y1 + 0.048, y2 - 0.048):
        marks.line((x1 + 0.06, y), (x2 - 0.06, y), 0.008, 0.0009)
        for x in np.arange(math.ceil(x1 * 5) / 5 + 0.2, x2 - 0.10, 0.2):
            marks.line((x, y), (x, y + (0.036 if y < 0 else -0.036)), 0.0045, 0.001)
    if zone == "floor":
        for radius, weight in ((0.27, 0.004), (0.45, 0.006), (0.51, 0.0025)):
            marks.arc((0.11, 0), radius, 0, 2 * math.pi, weight, 0.0012)
        for angle in (0, math.pi / 2, math.pi, 3 * math.pi / 2):
            p = np.array((math.cos(angle), math.sin(angle)))
            accents.line(
                tuple(p * 0.43 + (0.11, 0)), tuple(p * 0.54 + (0.11, 0)), 0.010, 0.0013
            )
    elif zone == "ball":
        marks.arc((0.21, 0), 0.36, math.pi / 2, 3 * math.pi / 2, 0.009, 0.0012)
        marks.arc((0.21, 0), 0.36, -math.pi / 2, math.pi / 2, 0.004, 0.0012)
        for x in (0.6, 1.0, 1.4, 1.8):
            marks.line((x, -0.23), (x, 0.23), 0.005, 0.001)
        accents.line((0.09, -0.15), (0.09, 0.15), 0.011, 0.0015)
    elif zone == "roller":
        for y in (-0.20, 0.20):
            marks.line((x1 + 0.06, y), (x2 - 0.06, y), 0.008, 0.0012)
        for x in np.arange(-0.52, 1.8, 0.24):
            accents.line((x, 0), (x + 0.11, 0), 0.006, 0.0012)
    else:
        for x in (x1 + 0.14, x2 - 0.14):
            marks.line((x, y1 + 0.10), (x, y2 - 0.10), 0.008, 0.001)
        for x in np.arange(x1 + 0.3, x2 - 0.2, 0.33):
            for y, sign in ((y1 + 0.15, 1), (y2 - 0.15, -1)):
                accents.line((x - 0.03, y), (x + 0.03, y + sign * 0.044), 0.008, 0.0014)


def venue_fragment(
    layout: dict,
    zone: str,
    textures: Path,
    scratch: Path,
    markings: VisualObjectCfg | None = None,
) -> SceneFragment:
    """Build the static court, signage and optional fixture markings."""
    data = layout["zones"][zone]
    materials = {
        "concourse": texture_material(textures, "concourse"),
        "oak": texture_material(textures, "oak"),
        "concrete": texture_material(textures, "concrete"),
        data["finish"]: texture_material(textures, data["finish"]),
        "frame": _paint("frame", "303c43", 0.37, 0.43),
        "reveal": _paint("reveal", "141f26", 0.68, 0.12),
        "line": _paint("line", "9ba9aa", 0.71),
        "accent": _paint("accent", data["accent"], 0.49, 0.17),
        "warm": _paint("warm", "ffd5a5", 0.37, emission=1.5),
        "cool": _paint("cool", "d5f0f8", 0.40, emission=0.59),
        "bench": _paint("bench", "455961", 0.57, 0.18),
    }
    repetitions = {
        "oak": (0.31, 0.68),
        "concrete": (1.52, 1.52),
        "concourse": (1.14, 1.14),
        "rubber": (0.83, 0.83),
        "sprint": (1.0, 1.0),
    }
    s = {name: Surface(repetitions.get(name, (1, 1))) for name in materials}
    y_wall = layout["wall_y"]
    h = layout["wall_height"]
    s["concourse"].floor(*layout["floor_bounds"], -0.002)
    _paint_floor(zone, s, data)

    # Timber slats use the H1 palette at a smaller spacing. Concrete wings
    # and the lower metal plinth frame the field of view and receive the light.
    s["reveal"].box((0, y_wall + 0.105, h / 2), (6.32, 0.15, h), 0.008)
    timber_center = 0.68 if zone in {"ball", "roller"} else -0.18
    timber_width = 3.90 if zone != "climb" else 2.10
    for x in np.arange(
        timber_center - timber_width / 2, timber_center + timber_width / 2, 0.091
    ):
        s["oak"].box((x, y_wall + 0.012, 1.15), (0.059, 0.070, 2.22), 0.006)
    for side in (-1, 1):
        x = 2.72 * side
        s["concrete"].box((x, y_wall + 0.01, h / 2), (1.04, 0.24, h), 0.010)
        s["frame"].box(
            (x - 0.42 * side, y_wall - 0.106, 1.47), (0.038, 0.042, 2.90), 0.004
        )
        s["frame"].box(
            (x - 0.08 * side, y_wall - 0.21, 0.112), (0.65, 0.26, 0.216), 0.023
        )
        s["bench"].box(
            (x - 0.08 * side, y_wall - 0.21, 0.217), (0.66, 0.263, 0.038), 0.010
        )
    s["frame"].box((0, y_wall - 0.095, 0.037), (6.13, 0.115, 0.066), 0.009)
    s["warm"].box((0, y_wall - 0.156, 0.046), (5.78, 0.008, 0.009), 0.003)
    s["concrete"].box((0, y_wall + 0.02, 2.78), (5.5, 0.16, 0.41), 0.010)
    for x in np.arange(-2.04, 2.26, 0.72):
        s["frame"].box((x, y_wall - 0.076, 2.75), (0.59, 0.058, 0.30), 0.012)
        s["cool"].box((x, y_wall - 0.111, 2.75), (0.521, 0.014, 0.225), 0.008)
    for x in (-1.73, 0, 1.73):
        s["frame"].box((x, 0.11, 2.955), (1.29, 0.24, 0.07), 0.014)
        s["cool"].box((x, 0.11, 2.912), (1.20, 0.16, 0.009), 0.004)

    board_x = 0.57 if zone in {"ball", "roller", "air"} else -0.23
    board_z = 1.43 if zone in {"air", "climb"} else 0.53
    board_width = 1.34
    s["frame"].box(
        (board_x, y_wall - 0.106, board_z), (board_width, 0.085, 0.35), 0.014
    )
    sign_path = scratch / f"{zone}-sign.png"
    _lettering(sign_path, data["title"], data["accent"])
    material = VisualMaterialCfg(
        uid=f"lab_{zone}_sign",
        base_color=[1, 1, 1, 1],
        roughness=0.46,
        base_color_texture=str(sign_path),
    )
    sign = Surface()
    x1, x2 = board_x - 0.65, board_x + 0.65
    z1, z2 = board_z - 0.166, board_z + 0.166
    sign.face(
        (
            (x1, y_wall - 0.150, z1),
            (x2, y_wall - 0.150, z1),
            (x2, y_wall - 0.150, z2),
            (x1, y_wall - 0.150, z2),
        ),
        ((0, 0), (1, 0), (1, 1), (0, 1)),
    )
    entities = [
        surface.config(name, materials[name])
        for name, surface in s.items()
        if surface.faces
    ]
    entities.append(sign.config("wayfinding", material))
    if markings is not None:
        entities.append(markings)
    return SceneFragment(entities)


def add_lighting(scene: SimulationManager, zone: str) -> None:
    """Light the selected court before the host prepares its World."""
    scene.set_emission_light((0.85, 0.91, 1.0), 3.6)
    if zone in {"air", "climb"}:
        # The wider camera frusta leave the front and side softboxes offscreen.
        _light(
            scene,
            "front_key",
            (0.56, -4.65, 3.20),
            (0.10, 0, 1.05),
            (2.42, 1.42),
            (1, 0.93, 0.84),
            51.0,
        )
        _light(
            scene,
            "side_fill",
            (-3.78, -0.44, 2.42),
            (0, 0, 1.0),
            (1.68, 0.80),
            (0.78, 0.90, 1),
            31.0,
        )
        _light(
            scene,
            "rim",
            (3.75, 1.10, 2.82),
            (0.22, 0, 1.10),
            (1.15, 0.55),
            (0.74, 0.88, 1),
            27.0,
        )
        for i, x in enumerate((-1.73, 0, 1.73)):
            _light(
                scene,
                f"ceiling_{i}",
                (x, 0.11, 2.902),
                (x, 0, 0.15),
                (1.18, 0.145),
                (1.0, 0.92, 0.79),
                23.0,
            )
        return
    _light(
        scene,
        "front_key",
        (0.62, -1.15, 1.79),
        (0.10, 0, 0.12),
        (1.86, 0.92),
        (1, 0.93, 0.84),
        26.0,
    )
    _light(
        scene,
        "side_fill",
        (-1.58, -0.22, 1.20),
        (0, 0, 0.22),
        (1.18, 0.72),
        (0.78, 0.9, 1),
        14.0,
    )
    _light(
        scene,
        "rim",
        (1.24, 0.89, 1.71),
        (0.22, 0, 0.24),
        (0.97, 0.37),
        (0.74, 0.88, 1),
        12.5,
    )
    _light(
        scene,
        "oak_wash",
        (-0.29, 0.42, 1.18),
        (-0.25, 1.48, 0.28),
        (2.48, 0.20),
        (1, 0.71, 0.44),
        4.8,
    )


def load_layout(path: Path = LAYOUT_PATH) -> dict:
    """Read the metre-scale venue plan and its policy motion assignments."""
    return json.loads(path.read_text(encoding="utf-8"))
