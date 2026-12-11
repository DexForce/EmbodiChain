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
"""Read the room layout and construct physical collision bodies."""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

CASES = ("juice-basket", "apple-bowl", "peaches-wood-tray", "mug-wire-basket")
CONTROL_DT = 0.02


def num(values) -> str:
    return " ".join(f"{x:.10g}" for x in values)


def smooth(t: float) -> float:
    return t * t * (3 - 2 * t)


def table_geom(world, name, shape) -> None:
    ET.SubElement(
        world,
        "geom",
        name=name,
        type="box",
        size=num(np.array(shape["size"]) / 2),
        pos=num(shape["pose"]["position"]),
        quat=num(shape["pose"]["quaternion"]),
        condim="6",
        friction="2 .04 .0005",
        priority="10",
        rgba=".65 .53 .4 1",
    )


def object_parts(
    scene: ET.Element,
    world: ET.Element,
    case: dict,
    name: str,
    role: str,
    assets: Path,
) -> ET.Element:
    cfg = case["custom_objects"][role]
    actor = case["layout"]["objects"][role]
    body = ET.SubElement(
        world,
        "body",
        name=name,
        pos=num(actor["pose"]["position"]),
        quat=num(actor["pose"]["quaternion"]),
    )
    ET.SubElement(body, "freejoint", name=f"{name}_free")
    weights = cfg.get(
        "collider_weights", [1 / len(cfg["colliders"])] * len(cfg["colliders"])
    )
    asset = scene.find("asset")
    for i, (mesh, weight) in enumerate(zip(cfg["colliders"], weights, strict=True)):
        part = f"{name}_{i}"
        ET.SubElement(
            asset, "mesh", name=part, file=str((assets / mesh).resolve(strict=True))
        )
        ET.SubElement(
            body,
            "geom",
            name=part,
            type="mesh",
            mesh=part,
            mass=str(cfg["mass_kg"] * weight),
            condim="4",
            friction="0.85 .035 .004",
            solref=".005 2",
            rgba=".55 .20 .10 1",
        )
    return body
