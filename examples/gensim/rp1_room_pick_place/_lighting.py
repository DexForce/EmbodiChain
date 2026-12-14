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
"""Lighting for the authored room and replay cameras."""

from __future__ import annotations

from embodichain.lab.sim import SimulationManager
from embodichain.lab.sim.cfg import LightCfg


def add_lighting(
    sim: SimulationManager, scale: float, *, rear_area: bool = True
) -> None:
    sim.set_emission_light((0.83, 0.91, 1.0), intensity=0.35 * scale)
    areas = (
        (
            "Daylight bounce behind the camera",
            (-1.63, -3.44, 2.02),
            (0.0, 1.0, -0.20),
            (2.72, 1.40),
            (1.0, 0.98, 0.94),
            16.0,
        ),
        (
            "Flush ceiling panel",
            (-1.84, 2.66, 2.734),
            (0.0, 0.0, -1.0),
            (0.72, 0.45),
            (1.0, 0.96, 0.88),
            16.0,
        ),
        (
            "Pendant diffuser",
            (0.12, 3.19, 1.895),
            (0, 0, -1),
            (0.14, 0.14),
            (1.0, 0.90, 0.79),
            7.0,
        ),
        (
            "Hallway flush light",
            (1.91, 4.41, 2.733),
            (0.0, 0.0, -1.0),
            (0.55, 0.36),
            (1.0, 0.97, 0.92),
            16.0,
        ),
    )
    for name, pos, direction, (width, height), color, intensity in (
        areas if rear_area else areas[1:]
    ):
        sim.add_light(
            LightCfg(
                uid=name,
                init_pos=pos,
                light_type="rect",
                direction=direction,
                rect_width=width,
                rect_height=height,
                color=color,
                intensity=intensity * scale,
            )
        )
    points = (
        ("Diffuse window daylight", (-2.40, 4.17, 2.21), (0.88, 0.94, 1.0), 32.0),
        ("Daylight ceiling reflection", (-1.54, 0.22, 2.67), (1.0, 0.98, 0.93), 31.0),
        ("Dining room ceiling reflection", (0.22, 3.11, 2.66), (1.0, 0.97, 0.91), 22.0),
        ("Kitchen daylight", (-0.72, 5.29, 2.42), (0.92, 0.97, 1.0), 29.0),
        ("Hallway wall reflection", (2.04, 4.65, 2.42), (0.96, 0.97, 1.0), 14.0),
    )
    if not rear_area:
        # The camera can see the south wall during the orbit. Point fills do not
        # leave a rectangular emitter in the reverse angles.
        points += (
            ("South fill west", (-2.45, -3.11, 2.41), (1.0, 0.98, 0.95), 13.0),
            ("South fill center", (-1.12, -3.11, 2.39), (1.0, 0.98, 0.93), 14.0),
            ("South fill east", (0.23, -3.11, 2.36), (1.0, 0.98, 0.92), 10.0),
        )
    for name, pos, color, intensity in points:
        sim.add_light(
            LightCfg(
                uid=name,
                init_pos=pos,
                light_type="point",
                radius=12.0,
                color=color,
                intensity=intensity * scale,
            )
        )
