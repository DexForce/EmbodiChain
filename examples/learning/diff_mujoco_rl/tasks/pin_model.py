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

"""Free, chamfered Panda pin and a 32-wall socket with 57 µm radial clearance."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from functools import lru_cache

import mujoco
import numpy as np
from scipy.optimize import least_squares

from .lift_models import build

__all__ = ["pin_scene", "pin_reference"]

DT = 0.0005
GUIDE = 0.470
RADIUS = 0.003993
CLEARANCE = 57e-6


def pin_scene(*, cylinder: bool = False) -> str:
    """Replace the lift cube with an unconstrained pin between two physical pads."""
    model = ET.fromstring(build("panda"))
    wb = model.find("worldbody")
    wb.remove(wb.find("body[@name='cube']"))
    model.find("option").set("timestep", str(DT))
    model.find("default/geom").set("solref", ".0015 1")
    asset = ET.Element("asset")
    model.insert(1, asset)
    vertices = " ".join(
        f"{r*math.cos(t)} {r*math.sin(t)} {z}"
        for z, r in [(-0.025, RADIUS - 0.0002), (-0.0248, RADIUS), (0.025, RADIUS)]
        for t in np.arange(96) * math.pi / 48
    )
    ET.SubElement(asset, "mesh", name="rod", vertex=vertices)
    bore = RADIUS + CLEARANCE
    for i in range(32):
        a = 2 * math.pi * i / 32
        x = GUIDE + (bore + 0.002) * math.cos(a)
        y = (bore + 0.002) * math.sin(a)
        ET.SubElement(
            wb,
            "geom",
            name=f"wall{i}",
            type="box",
            size=f".002 {(bore+.004)*math.tan(math.pi/32)} .0125",
            pos=f"{x} {y} .0125",
            quat=f"{math.cos(a/2)} 0 0 {math.sin(a/2)}",
            contype="1",
            conaffinity="6",
            solref=".001 1",
            friction=".30 .005 .0001",
        )
    pin = ET.SubElement(wb, "body", name="pinbody", pos=f"{GUIDE} 0 .052")
    ET.SubElement(pin, "freejoint", name="pinjoint")
    ET.SubElement(
        pin,
        "inertial",
        mass=".019",
        pos="0 0 0",
        diaginertia="4.04e-6 4.04e-6 1.515e-7",
    )
    ET.SubElement(
        pin,
        "geom",
        name="pin",
        type="mesh",
        mesh="rod",
        contype="2",
        conaffinity="5",
        friction=".3 .005 .0001",
    )
    if cylinder:
        # A true cylinder removes the chamfer. Use only for a separate transfer test.
        model.remove(asset)
        geom = pin.find("geom")
        geom.attrib.pop("mesh")
        geom.attrib.update(type="cylinder", size=f"{RADIUS} .025")
    return ET.tostring(model, encoding="unicode")


@lru_cache(maxsize=1)
def pin_reference() -> tuple[np.ndarray, np.ndarray]:
    """Precompute load-compensated IK as a function of commanded travel in mm."""
    xml = pin_scene()
    m = mujoco.MjModel.from_xml_string(xml)
    q = np.array([0.0, 0.27, 0.0, -2.5, 0.0, 2.8, np.pi / 4])
    d = mujoco.MjData(m)
    knots = []
    for z in np.linspace(0.067, 0.039, 57):

        def loss(x):
            d.qpos[:7] = x
            d.qpos[7:9] = 0.00399
            mujoco.mj_forward(m, d)
            site = d.site("tcp")
            return np.r_[
                10 * (site.xpos - [GUIDE, 0, z]),
                (site.xmat.reshape(3, 3) - np.diag([1, -1, -1])).flatten(),
                0.0001 * (x - q),
            ]

        q = least_squares(loss, q, gtol=1.0e-12, xtol=1.0e-12).x
        assert np.linalg.norm(loss(q)) < 1.0e-6
        jac = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jac, None, m.site("tcp").id)
        offset = (d.qfrc_bias[:7] + 0.019 * 9.81 * jac[2, :7]) / m.actuator_gainprm[
            :7, 0
        ]
        knots.append(np.r_[q, q + offset])
    knots = np.array(knots)
    t = np.arange(0, 2.1, DT)
    distance = np.interp(
        t, [0, 0.2, 0.42, 0.82, 1.75, 2.1], [0, 0, 0.0016, 0.0024, 0.0266, 0.0266]
    )
    ctrl = np.stack(
        [
            np.interp(distance, np.arange(len(knots)) * 0.0005, c)
            for c in knots[:, 7:].T
        ],
        axis=1,
    )
    start = np.r_[
        knots[0, :7], 0.00398, 0.00398, GUIDE, 0, 0.052, 1, 0, 0, 0, np.zeros(15)
    ]
    # Preserve the two interpolation grids used in the contact replay.
    lookup = np.stack(
        [np.interp(np.linspace(0, 0.0266, 267), distance, col) for col in ctrl.T],
        axis=1,
    )
    return start, lookup
